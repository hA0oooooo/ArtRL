"""One MI308X host. Each rank samples with the same 9B policy and contributes gradients."""

import json
import os
import sys
import time
import urllib.request
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

for optional in ("torchvision", "torchaudio", "librosa", "flash_attn", "fla", "causal_conv1d"):
    sys.modules[optional] = None
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
from backbone.torchtitan.rl.losses.dppo import DPPOLoss


def load(role):
    tok = AutoTokenizer.from_pretrained(role, local_files_only=True)
    model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        role, dtype=torch.bfloat16, local_files_only=True, output_loading_info=True
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise RuntimeError("checkpoint does not match the model")
    model.requires_grad_(False)
    if role == "solver":
        model.model.language_model.requires_grad_(True)
        model.lm_head.requires_grad_(True)
    return tok, model.to("cuda").eval()


@torch.no_grad()
def sample(pair, req, count):
    tok, model = pair
    chat = tok.apply_chat_template(
        req["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tok(chat, return_tensors="pt", add_special_tokens=False).to("cuda")
    record = req["op"] == "solve"
    out = model.generate(
        **inputs,
        do_sample=True,
        num_return_sequences=count,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        max_new_tokens=req["limit"],
        output_scores=record,
        return_dict_in_generate=True,
    )
    start = inputs.input_ids.size(1)
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos])
    generated = out.sequences[:, start:]
    if record:
        old = torch.stack(
            [
                score.float().log_softmax(-1).gather(1, generated[:, i : i + 1]).squeeze(1)
                for i, score in enumerate(out.scores)
            ],
            1,
        ).cpu()
    text, traces = [], []
    for i, ids in enumerate(generated.tolist()):
        stop = next((j + 1 for j, t in enumerate(ids) if t in stops), len(ids))
        text.append(
            dict(
                text=tok.decode(ids[:stop], skip_special_tokens=True), tokens=stop, complete=ids[stop - 1] in stops
            )
        )
        if record:
            traces.append((out.sequences[i, : start + stop].cpu().clone(), old[i, :stop].clone()))
    return text, traces


def train(model, traces, rewards, rank, size, state):
    """One group per update, with the original DPPO mask and sharded FP32 AdamW state."""
    rewards = torch.tensor(rewards, dtype=torch.float32)
    assert len(rewards) == len(traces) * size and 0 < rewards.sum() < len(rewards)
    adv = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-8)
    params = [p for p in model.parameters() if p.requires_grad]
    own = params[rank::size]
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.zero_grad(set_to_none=True)
    tokens = torch.tensor(sum(len(old) for _, old in traces), device="cpu")
    dist.all_reduce(tokens)
    objective = DPPOLoss(DPPOLoss.Config())
    for i, (seq, old) in enumerate(traces):
        n = len(old)
        ids = seq.unsqueeze(0).cuda()
        logits = model(input_ids=ids[:, :-1], use_cache=False, logits_to_keep=n).logits
        old = old.unsqueeze(0).cuda()
        loss, _ = objective(
            logits,
            ids[:, -n:],
            global_valid_tokens=tokens.item(),
            generator_logprobs=old,
            advantages=adv[rank * len(traces) + i].cuda().expand_as(old),
            loss_mask=torch.ones_like(old, dtype=torch.bool),
        )
        if not torch.isfinite(loss):
            raise ArithmeticError("invalid DPPO loss")
        loss.backward()
        del loss, logits
    for p in params:
        if p.grad is not None:
            # Gloo uses the host's loopback interface. Reduce in FP32 before rounding.
            buf = p.grad.detach().float().contiguous().cpu()
            dist.all_reduce(buf)
            p.grad.copy_(buf)
            del buf
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    if not state:
        master = [p.detach().float() for p in own]
        state["master"] = master
        state["optim"] = torch.optim.AdamW(master, lr=1.5e-6, weight_decay=0.0, foreach=False)
    watch = model.model.language_model.layers[0].mlp.down_proj.weight
    before = watch.detach().clone()
    for p, m in zip(own, state["master"]):
        if p.grad is not None:
            m.grad = p.grad.float()
            p.grad = None
    state["optim"].step()
    state["optim"].zero_grad(set_to_none=True)
    with torch.no_grad():
        for m, p in zip(state["master"], own):
            p.copy_(m)
        for i, p in enumerate(params):
            src = i % size
            buf = p.float().contiguous().cpu() if rank == src else torch.empty(p.shape, dtype=torch.float32)
            dist.broadcast(buf, src=src)
            if rank != src:
                p.copy_(buf)
            del buf
    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing_disable()
    model.eval()
    delta = (watch.detach() - before).float().norm().item()
    if not delta > 0:
        raise ArithmeticError("no change in layer 0")
    return dict(
        rank=rank,
        norm=norm.item(),
        delta=delta,
        tokens=tokens.item(),
        peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
    )


def exchange(url, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method="PUT" if data else "GET",
        headers={"Content-Type": "application/json"} if data else {},
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return None if data else json.load(resp)
        except OSError as e:
            if attempt == 3:
                raise RuntimeError(f"temporary storage: {getattr(e, 'code', type(e).__name__)}") from None
            time.sleep(2**attempt)


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    assert torch.version.hip and "MI308X" in torch.cuda.get_device_name()
    dist.init_process_group("gloo", timeout=timedelta(minutes=32))
    size = dist.get_world_size()
    check = torch.full((4096,), rank + 1.0, device="cuda", dtype=torch.bfloat16)
    buf = check.float().cpu()
    dist.all_reduce(buf)
    check.copy_(buf)
    if not check.eq(size * (size + 1) // 2).all():
        raise RuntimeError("incorrect device sum")
    print("ALLREDUCE_OK", rank, check[0].item(), flush=True)
    print(
        "DEVICE",
        rank,
        size,
        torch.cuda.get_device_name(),
        torch.cuda.get_device_properties(rank).total_memory // 2**30,
        flush=True,
    )
    links = json.loads(Path("channel.read.json").read_text())
    solver = load("solver")
    author, cache, state = None, {}, {}
    dist.barrier()
    if rank == 0:
        exchange(links["write"], dict(id=0, ready=size))
        print("READY", size, flush=True)
    for step in range(1, 65):
        obj = [None]
        if rank == 0:
            for _ in range(540):
                req = exchange(links["read"])
                if req["id"] == step or req.get("op") == "stop":
                    obj[0] = req
                    break
                time.sleep(2)
            else:
                obj[0] = {"op": "stop"}
        dist.broadcast_object_list(obj, device=torch.device("cpu"))
        req = obj[0]
        op = req["op"]
        if op == "stop":
            if rank == 0:
                exchange(links["write"], dict(id=-2, stopped=True))
            break
        print("BEGIN", rank, step, op, flush=True)
        torch.manual_seed(req.get("seed", 3407) + rank)
        result = []
        if op == "solve":
            assert req["count"] % size == 0
            result, cache[step] = sample(solver, req, req["count"] // size)
        elif op == "author" and rank == 0:
            if author is None:
                author = load("author")
            result, _ = sample(author, req, 1)
        elif op == "train":
            if author:
                del author
                author = None
                torch.cuda.empty_cache()
            result = [train(solver[1], cache[req["group"]], req["rewards"], rank, size, state)]
            cache.clear()
        gathered = [None] * size
        dist.all_gather_object(gathered, result)
        if rank == 0:
            rows = sum(gathered, [])
            print("DONE", step, op, len(rows), rows if op == "train" else "", flush=True)
            exchange(links["write"], dict(id=step, rows=rows))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

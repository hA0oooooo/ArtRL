"""Synchronous multi-node Solver update with one group per task."""

import hashlib
import json
import os
import time
import urllib.request
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from amd import exchange, load, train
from safetensors.torch import load_file, save_file


class SampleLogprobs:
    """Keep only the selected token's logprob, not a vocabulary tensor per step."""

    def __init__(self):
        self.last = None
        self.values = []

    def record(self, ids):
        if self.last is not None:
            self.values.append(self.last.gather(1, ids[:, -1:]).squeeze(1))

    def __call__(self, input_ids, scores):
        if self.last is None:
            if not torch.isfinite(scores).all():
                raise ArithmeticError("non-finite prompt logits")
        self.record(input_ids)
        self.last = scores.float().log_softmax(-1)
        return scores


@torch.no_grad()
def rollout(pair, prompt, seed, limit, count):
    tok, model = pair
    torch.manual_seed(seed)
    chat = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tok(chat, return_tensors="pt", add_special_tokens=False).to("cuda")
    recorder = SampleLogprobs()
    seq = model.generate(
        **inputs,
        do_sample=True,
        num_return_sequences=count,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        max_new_tokens=limit,
        logits_processor=[recorder],
    )
    recorder.record(seq)
    scores = torch.stack(recorder.values, 1).cpu()
    start = inputs.input_ids.shape[-1]
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos])
    outputs = []
    for ids, old in zip(seq.cpu().tolist(), scores, strict=True):
        end = next((j + 1 for j in range(start, len(ids)) if ids[j] in stops), len(ids))
        outputs.append(
            {
                "ids": ids[:end],
                "old": old[: end - start].tolist(),
                "text": tok.decode(ids[start:end], skip_special_tokens=True),
                "complete": ids[end - 1] in stops,
            }
        )
    return outputs


def checkpoint(model, links, rank, size):
    """Write a sharded HF checkpoint, read the shard back and verify every tensor."""
    state = model.state_dict()
    names = sorted(state, key=lambda name: -state[name].numel())
    local = {k: state[k].detach().cpu().contiguous() for k in names[rank::size]}
    filename = f"model-{rank + 1:05d}-of-{size:05d}.safetensors"
    part = Path(filename)
    save_file(local, str(part), metadata={"format": "pt"})
    length = part.stat().st_size
    with part.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    for attempt in range(3):
        try:
            with part.open("rb") as f:
                put = urllib.request.Request(
                    links["put"],
                    data=f,
                    method="PUT",
                    headers={
                        "Content-Length": str(length),
                        "Content-Type": "application/octet-stream",
                    },
                )
                with urllib.request.urlopen(put, timeout=480) as resp:
                    if resp.status != 200:
                        raise RuntimeError("checkpoint write failed")
            with (
                urllib.request.urlopen(links["get"], timeout=480) as resp,
                part.open("wb") as f,
            ):
                while block := resp.read(8 * 1024 * 1024):
                    f.write(block)
            with part.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                    raise ValueError("checkpoint digest mismatch")
            break
        except OSError as err:
            if attempt == 2 or part.stat().st_size != length:
                raise RuntimeError(f"shard {rank}: {type(err).__name__} {getattr(err, 'code', '')}") from None
            time.sleep(3)
    reload = load_file(str(part))
    with torch.no_grad():
        for k, v in reload.items():
            if not torch.equal(v, local[k]):
                raise ValueError("checkpoint tensor mismatch")
            state[k].copy_(v)
    part.unlink()
    return {
        "file": filename,
        "sha256": digest,
        "bytes": length,
        "names": list(local),
        "tensor_bytes": sum(v.numel() * v.element_size() for v in local.values()),
    }


def generate(pair, config, links, rank, size):
    local = {}
    pieces = 1 if config.get("evaluate") else max(1, size // len(config["prompts"]))
    assert 12 % pieces == 0
    for idx in range(rank, len(config["prompts"]) * pieces, size):
        local[idx] = rollout(
            pair,
            config["prompts"][idx // pieces],
            config["seed"]
            + (config["sample_ids"][idx] if "sample_ids" in config else idx),
            config["limit"],
            1 if config.get("author_role") else 12 // pieces,
        )
        print("BATCH", rank, idx, sum(len(r["old"]) for r in local[idx]), flush=True)
    exchange(links["parts"][rank]["trace"], local)
    groups = [None] * size
    dist.all_gather_object(groups, local)
    blocks = {i: rows for sub in groups for i, rows in sub.items()}
    all_rows = {
        i: [row for j in range(pieces) for row in blocks[i * pieces + j]]
        for i in range(len(config["prompts"]))
    }
    return [all_rows[i] for i in range(len(all_rows))]


def update(pair, all_rows, msg, state, rank, size):
    examples = []
    for i, rewards in enumerate(msg["rewards"]):
        assert len(rewards) == 12 and set(rewards) <= {0, 1}
        if 0 < sum(rewards) < 12:
            r = torch.tensor(rewards, dtype=torch.float32)
            advantages = (r - r.mean()) / (r.std(unbiased=False) + 1e-8)
            examples.extend(zip(all_rows[i], advantages, strict=True))
    assert len(msg["rewards"]) == len(all_rows) and examples
    # Balance variable length sequences; keep all samples of every mixed group.
    examples.sort(key=lambda x: -len(x[0]["ids"]))
    work = examples[rank::size]
    traces = [(torch.tensor(row["ids"]), torch.tensor(row["old"])) for row, _ in work]
    print("TRAIN", rank, len(work), len(examples) // 12, flush=True)
    metrics = train(
        pair[1], traces, None, rank, size, state, local_adv=[a for _, a in work]
    )
    print("UPDATE", rank, metrics["norm"], metrics["delta"], flush=True)
    return metrics


def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo", timeout=timedelta(minutes=55))
    rank, size = dist.get_rank(), dist.get_world_size()
    config = json.loads(Path("training.json").read_text())
    links = json.loads(Path("channel.read.json").read_text())
    assert size == len(links["parts"]) and torch.version.hip
    probe = torch.tensor(rank + 1, dtype=torch.long)
    dist.all_reduce(probe)
    assert probe.item() == size * (size + 1) // 2
    pair = load(config.get("author_role", "solver"))
    if rank == 0:
        print("READY", size, flush=True)
    state = {}
    steps = config.get("steps", 1)
    for step in range(steps):
        rows = generate(pair, config, links, rank, size)
        phase = 2 * step + 1
        if rank == 0:
            exchange(links["write"], {"id": phase, "rows": rows})
            print("PHASE grading", phase, flush=True)
        if config.get("evaluate"):
            dist.barrier()
            dist.destroy_process_group()
            return
        reply = [None]
        if rank == 0:
            for _ in range(540):
                msg = exchange(links["read"])
                if msg["id"] in (phase + 1, -2):
                    reply[0] = msg
                    break
                time.sleep(3)
        dist.broadcast_object_list(reply, src=0)
        msg = reply[0]
        if not msg or msg["id"] != phase + 1:
            raise RuntimeError("no verified rewards")
        metrics = update(pair, rows, msg, state, rank, size)
        metrics["optimizer_step"] = int(
            next(iter(state["optim"].state.values()))["step"].item()
        )
        assert metrics["optimizer_step"] == step + 1
        if step + 1 < steps:
            records = [None] * size
            dist.all_gather_object(records, metrics)
            if rank == 0:
                exchange(links["write"], {"id": phase + 1, "metrics": records})
                for _ in range(900):
                    nxt = exchange(links["read"])
                    if nxt["id"] in (phase + 2, -2):
                        reply[0] = nxt
                        break
                    time.sleep(3)
            dist.broadcast_object_list(reply, src=0)
            if reply[0]["id"] != phase + 2:
                raise RuntimeError("missing next batch")
            config.update(prompts=reply[0]["prompts"], seed=reply[0]["seed"])
    dist.barrier()
    shard = checkpoint(pair[1], links["parts"][rank], rank, size)
    print("SAVED", rank, shard["bytes"], flush=True)
    result = [None] * size
    dist.all_gather_object(result, {"metrics": metrics, "shard": shard})
    if rank == 0:
        exchange(links["write"], {"id": 2 * steps, "rows": result})
        print("FINISH", size, flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

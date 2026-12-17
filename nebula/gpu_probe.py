"""Nebula single GPU diagnostic only. One disposable optimizer step, no checkpoint."""
import json
import os
from pathlib import Path
import sys

# The queue base may carry audio or vision extensions built for another torch ABI.
# This one-process, text-only check uses the reference PyTorch kernels.
if not os.getenv("ART_DPPO_CHECK"):
    for optional in ("torchaudio", "torchvision", "librosa", "fla", "causal_conv1d", "flash_attn"):
        sys.modules[optional] = None
here = Path(__file__).resolve().parent
os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")


def dppo_control(model, tokens):
    """Two possible next tokens with fixed opposite advantages. No task reward."""
    import torch
    from backbone.torchtitan.rl.losses.dppo import DPPOLoss
    from torchtitan.components.loss import compute_logprobs

    output = model(**tokens, use_cache=False, logits_to_keep=1)
    logits = output.logits.float().expand(2, -1, -1).contiguous()
    labels = logits[0].detach().topk(2).indices.T.contiguous()
    old = compute_logprobs(logits.detach(), labels)
    advantages = torch.tensor([[1.0], [-1.0]], device=logits.device)
    loss, _ = DPPOLoss(DPPOLoss.Config())(
        logits, labels, global_valid_tokens=2, generator_logprobs=old,
        advantages=advantages, loss_mask=torch.ones_like(labels, dtype=torch.bool))
    return loss


def probe(model_dir, sample, device):
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    tokens = tokenizer(sample["prompt"], return_tensors="pt", truncation=True, max_length=64).to(device)
    model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.bfloat16, output_loading_info=True
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise RuntimeError("Missing or mismatched model weights")
    model.to(device).train()
    # A differentiability test on the seed prompt, not an RL objective.
    dppo = bool(os.getenv("ART_DPPO_CHECK"))
    loss = dppo_control(model, tokens) if dppo else model(**tokens, labels=tokens.input_ids, use_cache=False).loss
    loss.backward()
    grad = model.model.language_model.layers[0].mlp.down_proj.weight.grad
    if grad is None or not torch.isfinite(loss) or not torch.isfinite(grad).all() or not grad.norm() > 0:
        raise RuntimeError("Non-finite loss or invalid gradient")
    weight = model.model.language_model.layers[0].mlp.down_proj.weight
    before = weight.detach().clone()
    # Plain SGD keeps the full BF16 smoke under 48 GiB without optimizer state.
    torch.optim.SGD(model.parameters(), lr=1e-3, foreach=False).step()
    delta = (weight.detach() - before).float().norm()
    if not torch.isfinite(delta) or not delta > 0:
        raise RuntimeError("expected a finite nonzero weight change")
    print(json.dumps(dict(
        result="DPPO_CONTROL_OK" if dppo else "OPTIMIZER_STEP_OK", seed=sample["id"], tokens=tokens.input_ids.shape[1],
        loss=loss.item(), grad_norm=grad.norm().item(), peak_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else 0,
        optimizer_steps=1, weight_delta=delta.item(),
    )))


if __name__ == "__main__":
    import torch

    family = sys.argv[2]
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 GPU required")
    name = torch.cuda.get_device_name(0)
    if (family not in name.lower() or bool(torch.version.hip) != (family == "mi308x")
            or torch.cuda.get_device_properties(0).total_memory < 44 * 2**30):
        raise RuntimeError(f"unexpected GPU: {name}")
    print("HIP" if torch.version.hip else "CUDA", torch.version.hip or torch.version.cuda, name, flush=True)
    model_dir = Path(sys.argv[1])
    sample = json.loads((here / "sample.json").read_text())
    probe(model_dir, sample, "cuda")

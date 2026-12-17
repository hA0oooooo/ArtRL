"""Test a local 27B task author with the same Responses and Codex protocol as Evolve."""
import argparse
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

MODEL = "Qwen3.8-27B"
BASE = "http://127.0.0.1:8077/v1"


def command(model_dir, tp, context=32768):
    return [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", model_dir, "--served-model-name", MODEL,
            "--host", "127.0.0.1", "--port", "8077", "--tensor-parallel-size", str(tp),
            "--dtype", "bfloat16", "--max-model-len", str(context), "--max-num-seqs", "1",
            "--reasoning-parser", "qwen3", "--enable-auto-tool-choice",
            "--tool-call-parser", "qwen3_coder"]


def check_tools(url, key):
    with tempfile.TemporaryDirectory() as tmp:
        nonce = secrets.token_hex(8)
        (Path(tmp) / "seed.txt").write_text(nonce)
        env = {"PATH": os.environ["PATH"], "HOME": tmp, "CODEX_HOME": tmp, "OPENAI_API_KEY": key}
        cmd = [shutil.which("codex"), "exec", "--sandbox", "read-only", "--ephemeral",
               "--ignore-user-config", "--skip-git-repo-check", "-m", MODEL]
        for opt in ["model_provider=oai", "model_providers.oai.name=openai",
                    "model_providers.oai.wire_api=responses", "model_providers.oai.base_url=" + url,
                    "model_providers.oai.env_key=OPENAI_API_KEY", "model_reasoning_effort=xhigh",
                    "web_search=disabled", "model_providers.oai.request_max_retries=0",
                    "model_providers.oai.stream_max_retries=0"]:
            cmd.extend(["-c", opt])
        result = subprocess.run(cmd + ["-"], cwd=tmp, env=env, capture_output=True,
                                text=True, timeout=180, input="Read seed.txt with a tool and reply with only its contents.")
        if result.returncode or result.stdout.strip() != nonce:
            hint = [tag for tag in ("401", "403", "404", "400", "stream", "bwrap", "landlock", "context",
                                     "failed", "permission denied", "operation not permitted", "seed.txt", "invalid")
                    if tag in result.stderr.lower()]
            raise RuntimeError(f"Codex tool check failed (exit {result.returncode}, {hint})")
        print("AUTHOR_TOOL_OK", MODEL, flush=True)


def draft(model_dir):
    """Bounded, prompt-only control. Never publish a draft as an accepted rewrite."""
    for module in ("torchvision", "torchaudio", "librosa", "flash_attn", "fla", "causal_conv1d"):
        sys.modules[module] = None
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.bfloat16, local_files_only=True, output_loading_info=True)
    if info["missing_keys"] or info["mismatched_keys"]:
        raise RuntimeError("weights mismatch")
    model.to("cuda").eval()
    print("AUTHOR_27B_LOADED", sum(p.numel() for p in model.parameters()), flush=True)
    row = json.loads(Path(__file__).with_name("sample.json").read_text())
    instruction = ("Propose one harder, independently testable variant of this terminal task. Give one "
                   "specific added requirement, an input and the expected outcome. Preserve existing "
                   "behavior and do not reveal the solution. Use fewer than 160 words.\n\n" + row["prompt"])
    prompt = tok.apply_chat_template([dict(role="user", content=instruction)], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=400, do_sample=False)
    new = ids[0, inputs.input_ids.size(1):]
    text = tok.decode(new, skip_special_tokens=True).strip()
    if len(text) <= 40 or new.numel() >= 400:
        raise RuntimeError("short or incomplete draft")
    print("DRAFT_TEXT", json.dumps(text), flush=True)
    print("AUTHOR_DRAFT_OK", row["id"], new.numel(), torch.cuda.max_memory_allocated())


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir")
    parser.add_argument("family", choices=("4090", "mi308x"))
    parser.add_argument("--tp", type=int)
    parser.add_argument("--serve", action="store_true", help="stay on loopback after the tool check")
    parser.add_argument("--draft", action="store_true")
    parser.add_argument("--context", type=int)
    args = parser.parse_args()
    tp = args.tp or (1 if args.family == "mi308x" else 2)
    if torch.cuda.device_count() < tp or not torch.cuda.is_bf16_supported():
        raise RuntimeError("insufficient BF16 devices")
    for i in range(tp):
        name = torch.cuda.get_device_name(i)
        if (args.family not in name.lower() or bool(torch.version.hip) != (args.family == "mi308x")
                or torch.cuda.get_device_properties(i).total_memory < (64 if tp == 1 else 44) * 2**30):
            raise RuntimeError(f"wrong runtime or card: {name}")
    if args.draft:
        if args.serve or tp != 1 or args.family != "mi308x":
            parser.error("draft mode requires one MI308X without --serve")
        return draft(args.model_dir)
    if args.serve:
        (key,) = Path(os.environ["ART_QWEN_KEY_FILE"]).read_text().strip().splitlines()
    else:
        key = secrets.token_urlsafe(24)
    context = args.context or (131072 if args.serve else 32768)
    env = dict(os.environ, VLLM_API_KEY=key, HF_HUB_OFFLINE="1")
    server = subprocess.Popen(command(args.model_dir, tp, context), env=env)
    try:
        deadline = time.monotonic() + 1200
        req = urllib.request.Request(BASE + "/models", headers={"Authorization": "Bearer " + key})
        while server.poll() is None and time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(req, timeout=4) as response:
                    models = json.load(response)["data"]
                if [m["id"] for m in models] == [MODEL]:
                    break
            except OSError:
                pass
            time.sleep(3)
        else:
            raise RuntimeError("27B engine did not become ready")
        print("AUTHOR_ENGINE_READY", MODEL, flush=True)
        probe = urllib.request.Request(BASE + "/chat/completions", json.dumps(dict(
            model=MODEL, messages=[dict(role="user", content="Reply with just OK.")],
            max_tokens=128, temperature=0, chat_template_kwargs={"enable_thinking": False}
        )).encode(), headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        with urllib.request.urlopen(probe, timeout=120) as response:
            reply = json.load(response)["choices"][0]["message"]["content"]
        if not reply or "OK" not in reply:
            raise RuntimeError("no usable text from 27B")
        print("AUTHOR_INFERENCE_OK", MODEL, flush=True)
        sample = Path(__file__).with_name("sample.json")
        if sample.exists():
            seed = json.loads(sample.read_text())
            instruction = ("Propose one harder, independently testable variant of the following terminal task. "
                           "Give one new constraint and a concrete input that tests it. Do not give a solution. "
                           "Use fewer than 120 words.\n\n" + seed["prompt"])
            draft = urllib.request.Request(BASE + "/chat/completions", json.dumps(dict(
                model=MODEL, messages=[dict(role="user", content=instruction)],
                max_tokens=384, temperature=0, chat_template_kwargs={"enable_thinking": False}
            )).encode(), headers=probe.headers)
            with urllib.request.urlopen(draft, timeout=180) as response:
                choice = json.load(response)["choices"][0]
            text = choice["message"]["content"]
            if not text or len(text) < 60 or choice["finish_reason"] != "stop":
                raise RuntimeError("short or incomplete rewrite draft")
            print("AUTHOR_DRAFT", seed["id"], json.dumps(text), flush=True)
        check_tools(BASE, key)
        if args.serve:
            print("AUTHOR_SERVING", MODEL, BASE, context, flush=True)
            raise SystemExit(server.wait())
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


if __name__ == "__main__":
    main()

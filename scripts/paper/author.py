"""Serve the frozen task author on loopback. Check the same Responses protocol Codex uses."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

MODEL = "Qwen3.8-27B"


def check(url):
    with urlopen(url + "/models", timeout=10) as response:
        if MODEL not in {entry["id"] for entry in json.load(response)["data"]}:
            raise ValueError("wrong author model")
    body = dict(model=MODEL, input="Call read_task once to inspect instruction.md before editing.",
                tools=[dict(type="function", name="read_task", description="Read the task instruction.",
                            parameters={"type": "object", "properties": {}, "required": []})],
                stream=True, store=False)
    req = Request(url + "/responses", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=240) as response:
        for line in response:
            if not line.startswith(b"data: {"):
                continue
            event = json.loads(line[6:])
            if event["type"] == "response.completed":
                calls = [x for x in event["response"]["output"] if x["type"] == "function_call"]
                if len(calls) == 1 and calls[0]["name"] == "read_task" and json.loads(calls[0]["arguments"]) == {}:
                    print("ART_AUTHOR", json.dumps(dict(model=MODEL, streaming=True, tool_call=True)), flush=True)
                    return
    raise RuntimeError("no completed read_task call")


def serve(model, port, tp, probe):
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", str(model),
           "--served-model-name", MODEL, "--host", "127.0.0.1", "--port", str(port),
           "--tensor-parallel-size", str(tp), "--enable-auto-tool-choice",
           "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3"]
    server = subprocess.Popen(cmd)
    try:
        url = f"http://127.0.0.1:{port}/v1"
        while server.poll() is None:
            try:
                with urlopen(url + "/models", timeout=3):
                    break
            except URLError:
                time.sleep(5)
        else:
            raise RuntimeError(f"author server exited with code {server.returncode}")
        check(url)
        if not probe:
            sys.exit(server.wait())
    finally:
        if server.poll() is None:
            server.terminate()
            server.wait(timeout=90)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--port", type=int, default=8037)
    p.add_argument("--tp", type=int, default=2)
    p.add_argument("--probe", action="store_true")
    args = p.parse_args()
    serve(args.model, args.port, args.tp, args.probe)

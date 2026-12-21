"""Run inside the selected worker image before scheduling a full training allocation."""
import importlib.metadata as metadata
import json
import shutil
import sys
from pathlib import Path

import torch


def inspect_runtime():
    versions = {}
    for name in ('torch', 'vllm', 'amdsmi', 'torchmonarch', 'torchstore', 'harbor', 'transformers',
                 'flash-attn-4', 'flash-linear-attention', 'triton', 'daytona'):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return dict(python=sys.version.split()[0], packages=versions,
                hip=torch.version.hip, cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                cards=torch.cuda.device_count(),
                tools={x: bool(shutil.which(x)) for x in ('docker', 'ssh', 'codex', 'jq')},
                free_gib=shutil.disk_usage(Path.cwd()).free // 2**30)


if __name__ == '__main__':
    print('ART_RUNTIME', json.dumps(inspect_runtime()), flush=True)
    if '--platform' in sys.argv or '--setup' in sys.argv:
        import vllm.platforms as platforms

        print("ART_PLATFORM", platforms.current_platform.device_type, flush=True)
        if not platforms.current_platform.is_rocm():
            import amdsmi
            amdsmi.amdsmi_init()
            print('AMD SMI devices', len(amdsmi.amdsmi_get_processor_handles()))
            raise SystemExit("vLLM did not select the ROCm device")
    if '--setup' in sys.argv:
        # Exercise the released controller, actors and weight loading. Stop before rollouts.
        import asyncio
        from unittest.mock import patch
        print('Initializing native 9B controller', flush=True)
        from backbone.torchtitan.rl import train

        async def stop_after_setup(controller):
            print("ART_SETUP", json.dumps({"setup": True, "optimizer_steps": 0}), flush=True)

        sys.argv.remove("--setup")
        with patch.object(train.Controller, "run", stop_after_setup):
            asyncio.run(train.main())
        if not train._TRAINING_COMPLETED.is_set():
            raise SystemExit("Controller setup was interrupted before rollouts")
    if '--imports' in sys.argv:
        import importlib
        failures = {}
        for module in ('monarch.actor', 'torchstore', 'vllm', 'harbor.agents.terminus_2',
                       'backbone.torchtitan.rl.train', 'backbone.torchtitan.tmax.rollouter',
                       'backbone.torchtitan.tmax.config_registry', 'monarch.common._C'):
            try:
                importlib.import_module(module)
            except Exception as exc:
                failures[module] = f'{type(exc).__name__}: {str(exc)[:140]}'
        print('ART_IMPORTS', json.dumps(failures), flush=True)
        sys.exit(1 if failures else 0)

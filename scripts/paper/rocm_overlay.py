"""Worker-only vLLM overlay for the MI308X image. The base installation stays unchanged."""
import ast
from importlib import metadata
from pathlib import Path

import torch


def install(target):
    # vLLM's ROCm name lookup calls amdsmi_get_gpu_asic_info, which aborts here.
    # Use PyTorch's real device name on the same logical ordinal in every actor.
    package = metadata.distribution("vllm")
    if package.version != "0.27.0+rocm1000":
        raise RuntimeError("check the ROCm device API before changing the vLLM version")
    src = Path(package.locate_file("vllm"))
    dst = target / "vllm"
    for folder, exclude in (("", "platforms"), ("platforms", "rocm.py")):
        (dst / folder).mkdir(parents=True, exist_ok=True)
        for item in (src / folder).iterdir():
            if item.name not in (exclude, "__pycache__"):
                (dst / folder / item.name).symlink_to(item)
    module = Path("platforms/rocm.py")
    # Resolve before spawning vLLM. Importing a platform must not initialize HIP in the parent.
    props = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
    arch, = {p.gcnArchName.split(":")[0] for p in props}
    name, = {p.name.replace(" ", "_") for p in props}
    source = (src / module).read_text()
    lines = source.splitlines(keepends=True)
    changes = {"_query_gcn_arch_from_amdsmi": arch, "get_device_name": name}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef) and node.name in changes:
            first, last = node.body[0].lineno - 1, node.end_lineno
            result = changes.pop(node.name)
            lines[first] = " " * (node.col_offset + 4) + f"return {result!r}\n"
            lines[first + 1:last] = [""] * (last - first - 1)
    if changes:
        raise RuntimeError(f"unknown vLLM device functions: {changes.keys()}")
    (dst / module).write_text("".join(lines))
    print("ROCm device", name, arch, flush=True)


if __name__ == "__main__":
    install(Path("rocm"))

"""Check that PyTorch can see and use an NVIDIA GPU.

Run:
    .venv-gpu/bin/python scripts/check_gpu.py

Exit code 0 means a CUDA matmul and AMP step succeeded.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
import time


def run_cmd(cmd):
    try:
        return subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True).strip()
    except Exception as exc:
        return f"<failed: {exc}>"


def main() -> int:
    import torch

    print("=" * 70)
    print("Python:", sys.version.replace("\n", " "))
    print("Platform:", platform.platform())
    print("PyTorch:", torch.__version__)
    print("PyTorch CUDA build:", torch.version.cuda)
    print("cuDNN:", torch.backends.cudnn.version())
    print("CUDA available:", torch.cuda.is_available())

    if shutil.which("nvidia-smi"):
        print("-" * 70)
        print(run_cmd(["nvidia-smi"]))
    else:
        print("nvidia-smi: not found")

    if not torch.cuda.is_available():
        print("=" * 70)
        print("GPU NOT AVAILABLE")
        print("Common causes:")
        print("- NVIDIA driver not installed or too old")
        print("- running inside a container/WSL without GPU passthrough")
        print("- PyTorch wheel is CPU-only (look for '+cpu' in the version)")
        print("- /dev/nvidia* or /dev/dxg not exposed")
        print("Try: nvidia-smi; then reinstall torch with a CUDA wheel (see docs/usage_guide.md)")
        return 1

    print("-" * 70)
    n = torch.cuda.device_count()
    print("CUDA device count:", n)
    for i in range(n):
        props = torch.cuda.get_device_properties(i)
        print(
            f"GPU {i}: {props.name} | capability {props.major}.{props.minor} | "
            f"memory {props.total_memory / 1024**3:.1f} GiB"
        )

    major, minor = torch.cuda.get_device_capability(0)
    if major >= 12:
        cuda_ver = torch.version.cuda
        if cuda_ver is None or tuple(int(x) for x in cuda_ver.split(".")[:2]) < (12, 8):
            print("WARNING: Blackwell-class GPU needs a cu128+ PyTorch wheel.")
            print("Install with: pip install torch --index-url https://download.pytorch.org/whl/cu128")

    # Basic CUDA matmul
    print("-" * 70)
    x = torch.randn(2048, 2048, device="cuda", dtype=torch.float32)
    torch.cuda.synchronize()
    t0 = time.time()
    y = x @ x
    torch.cuda.synchronize()
    dt = time.time() - t0
    print(f"CUDA matmul 2048x2048: ok ({dt * 1000:.1f} ms, checksum {float(y[0, 0]):.3f})")

    # AMP path used by the trainer
    with torch.amp.autocast("cuda", dtype=torch.float16):
        z = x @ x
    torch.cuda.synchronize()
    print("AMP autocast matmul: ok", tuple(z.shape))

    # GradScaler path used by the trainer
    scaler = torch.amp.GradScaler("cuda")
    loss = (x @ x).float().mean()
    scaler.scale(loss).backward()
    print("GradScaler: ok")

    print("=" * 70)
    print("GPU CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

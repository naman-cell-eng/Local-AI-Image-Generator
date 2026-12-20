"""Select an existing CUDA Python before loading the Studio UI."""
import os
import subprocess
import sys
from pathlib import Path


def check_runtime():
    print(f"Checking PyTorch and CUDA with {sys.executable} ...", flush=True)
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(f"PyTorch {torch.__version__} cannot access CUDA")
    print("CUDA available. Checking image libraries ...", flush=True)
    import PIL
    import accelerate
    import diffusers
    import safetensors
    import transformers

    print(f"PyTorch: {torch.__version__} | {torch.cuda.get_device_name(0)}",
          flush=True)


def ensure_runtime(script):
    try:
        check_runtime()
        return
    except Exception as exc:
        print(f"Cannot use {sys.executable}: {exc}", file=sys.stderr)

    # A child validates its own runtime. Never bounce between two broken environments.
    if "--studio-child" in sys.argv:
        raise SystemExit(72)
    root = Path(script).resolve().parent
    relative = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    for folder in ("venv", ".venv"):
        candidate = root / folder / relative
        # Keep symlinked venv executables distinct from the base Python.
        if not candidate.is_file() or candidate == Path(sys.executable).absolute():
            continue
        print(f"Trying {candidate}", flush=True)
        try:
            command = [str(candidate), str(script)]
            if "--check" in sys.argv:
                command.append("--check")
            result = subprocess.run([*command, "--studio-child"])
        except OSError as exc:
            print(exc, file=sys.stderr)
            continue
        except KeyboardInterrupt:
            raise SystemExit(0)
        if result.returncode != 72:
            raise SystemExit(result.returncode)
    raise SystemExit(
        "Studio stopped before opening the browser. Use the Python environment that ran "
        "your original generator. In PowerShell run:\n"
        '& "C:\\path\\to\\your\\environment\\Scripts\\python.exe" .\\studio_server.py\n'
        "No packages or model files were changed."
    )

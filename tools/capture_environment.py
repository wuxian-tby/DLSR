"""Record the actual runtime environment without claiming it was benchmarked."""
import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path


def capture():
    packages = {}
    for name in ("torch", "transformers", "einops", "numpy", "scikit-learn", "tqdm"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    result = {"python": sys.version, "platform": platform.platform(),
              "packages": packages, "git_commit": commit}
    try:
        import torch
        result["cuda_runtime"] = torch.version.cuda
        result["cuda_available"] = torch.cuda.is_available()
        result["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception as exc:
        result["torch_runtime_error"] = str(exc)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/environment.json"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(capture(), indent=2), encoding="utf-8")
    print(f"Environment written to {args.output}")

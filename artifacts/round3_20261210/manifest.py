"""Round 3's manifest: the environment, every file's size and SHA-256 (checkpoints included), and the
summaries of the large outputs that stay out of git. Nothing is rerun.

    PYTHONNOUSERSITE=1 python artifacts/round3_20261210/manifest.py

Writes manifest.json next to this file, never overwriting it.

  environment  Python and package versions, the GPU
  files        every file in this folder except this manifest, logs/ and __pycache__/: size and SHA-256.
               The checkpoints (*.zip) stay out of git; their hashes here identify a kept copy.
  large        the validation outputs (R2_eval/validation_*.json, about 2 MB each), which stay out of
               git: per checkpoint, the counts the report and results.json cite
"""

from __future__ import annotations

import hashlib
import json
import platform
from importlib import metadata
from pathlib import Path

import torch

HERE = Path("artifacts/round3_20261210")
OUT = HERE / "manifest.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; never overwritten")
    packages = ("torch", "stable-baselines3", "gymnasium", "mani-skill", "sapien", "numpy", "matplotlib")
    environment = {"python": platform.python_version(),
                   "packages": {p: metadata.version(p) for p in packages},
                   "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}

    files = {}
    for path in sorted(HERE.rglob("*")):
        if not path.is_file() or path == OUT:
            continue
        if "logs" in path.parts or "__pycache__" in path.parts:
            continue
        files[str(path)] = {"bytes": path.stat().st_size, "sha256": sha256(path)}

    large = {}
    for path in sorted((HERE / "R2_eval").glob("validation_*.json")):
        data = json.loads(path.read_text())
        large[str(path)] = {
            "sha256": files[str(path)]["sha256"],
            "hole": data["hole"], "scenes": data["scenes"],
            "policies": {policy: {k: v for k, v in result.items() if k not in ("rows", "failures")}
                         for policy, result in data["policies"].items()},
        }

    OUT.write_text(json.dumps({"environment": environment, "files": files, "large": large}, indent=2))
    zips = sum(1 for f in files if f.endswith(".zip"))
    print(f"wrote {OUT}: {len(files)} files ({zips} checkpoints), {len(large)} large outputs summarised")


if __name__ == "__main__":
    main()

"""P3's manifest: the environment and every file's size and SHA-256. Nothing is rerun.

    PYTHONNOUSERSITE=1 python artifacts/p3_reuse_20261210/manifest.py

Writes manifest.json next to this file, never overwriting it. The per-episode test outputs
(s1_test_*.json, 1.5-2.9 MB each) stay out of git; their hashes here identify a kept copy, and
s1_summary.json, which is tracked, holds every count the report cites.
"""

from __future__ import annotations

import hashlib
import json
import platform
from importlib import metadata
from pathlib import Path

HERE = Path("artifacts/p3_reuse_20261210")
OUT = HERE / "manifest.json"


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; never overwritten")
    packages = ("torch", "stable-baselines3", "gymnasium", "mani-skill", "sapien", "numpy")
    files = {str(p): {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
             for p in sorted(HERE.rglob("*"))
             if p.is_file() and p != OUT and "logs" not in p.parts and "__pycache__" not in p.parts}
    OUT.write_text(json.dumps({"python": platform.python_version(),
                               "packages": {p: metadata.version(p) for p in packages}, "files": files}, indent=2))
    print(f"wrote {OUT}: {len(files)} files")


if __name__ == "__main__":
    main()

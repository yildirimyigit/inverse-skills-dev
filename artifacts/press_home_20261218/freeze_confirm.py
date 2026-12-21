"""Writes frozen_confirm.json: the hashes of every file the confirmatory evaluation (CONFIRM.md) runs with,
written before any run on its scenes (9800-9849). Run from the repository root."""
import hashlib, json
from pathlib import Path
diagnostic = json.loads(Path("artifacts/press_home_20261218/frozen_diagnostic.json").read_text())["files"]
FILES = [*diagnostic,
    "artifacts/press_home_20261218/CONFIRM.md",
    "scripts/press_home_confirm.py",
]
out = Path("artifacts/press_home_20261218/frozen_confirm.json")
if out.exists():
    raise SystemExit(f"{out} exists")
out.write_text(json.dumps({"frozen_on": "2026-12-21", "stage": "confirmatory evaluation",
    "files": {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in FILES}}, indent=2))
print("wrote", out, len(FILES), "files")

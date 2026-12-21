"""Writes frozen_diagnostic.json: the hashes of every file the drift diagnostic (DIAGNOSTIC.md) runs with,
written before any run on its scenes (9700-9719). Run from the repository root."""
import hashlib, json
from pathlib import Path
feasibility = json.loads(Path("artifacts/press_home_20261218/frozen_feasibility.json").read_text())["files"]
FILES = [*feasibility,
    "artifacts/press_home_20261218/DIAGNOSTIC.md",
    "src/inverse_skills/envs/press_reach_clear.py", "tests/test_press_reach_clear.py",
    "scripts/press_home_diagnostic.py",
]
out = Path("artifacts/press_home_20261218/frozen_diagnostic.json")
if out.exists():
    raise SystemExit(f"{out} exists")
out.write_text(json.dumps({"frozen_on": "2026-12-21", "stage": "drift diagnostic",
    "files": {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in FILES}}, indent=2))
print("wrote", out, len(FILES), "files")

"""Writes frozen_feasibility.json: the hashes of every file H1-H4 run with (PROTOCOL.md §5), written after
the calibration and before any H1-H4 run. Run from the repository root.

The calibration's files (frozen.json) are listed again, with the tightened module, its tests, the H1-H4
script, the Stage 1-2 script H3 calls and the calibration's values. H4's checkpoints are checked by
press_reach_stage4.py against the SHA-256 in each run's summary.json (committed in 411e3c5)."""
import hashlib, json
from pathlib import Path
calibration = json.loads(Path("artifacts/press_home_20261218/frozen.json").read_text())["files"]
FILES = [*calibration,
    "artifacts/press_home_20261218/calibration/values.json",
    "src/inverse_skills/envs/press_reach_home.py", "tests/test_press_reach_home.py",
    "scripts/press_home_feasibility.py", "scripts/press_reach_stage12.py",
]
out = Path("artifacts/press_home_20261218/frozen_feasibility.json")
if out.exists():
    raise SystemExit(f"{out} exists")
out.write_text(json.dumps({"frozen_on": "2026-12-21", "stage": "feasibility H1-H4",
    "files": {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in FILES}}, indent=2))
print("wrote", out, len(FILES), "files")

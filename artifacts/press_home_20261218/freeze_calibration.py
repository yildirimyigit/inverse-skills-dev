"""Writes frozen.json: the hashes of every file the calibration runs with. Run from the repository root."""
import hashlib, json
from pathlib import Path
FILES = [
    "artifacts/press_home_20261218/PROTOCOL.md",
    "scripts/press_home_calibrate.py", "scripts/press_home_analyze.py",
    "scripts/press_reach_stage4.py", "scripts/press_stage4_execute.py",
    "scripts/press_stage0_common.py", "scripts/press_stage0b_common.py",
    "src/inverse_skills/envs/press_reach.py", "src/inverse_skills/envs/press_hole_env.py",
    "src/inverse_skills/envs/press_executive.py", "src/inverse_skills/envs/press_predicates.py",
    "src/inverse_skills/envs/press_primitives.py", "src/inverse_skills/envs/press_env.py",
    "src/inverse_skills/envs/press_domain.py", "src/inverse_skills/envs/press_skill_io.py",
    "src/inverse_skills/operators/hole_planner.py", "src/inverse_skills/operators/exact_hole_planner.py",
    "src/inverse_skills/operators/restoration.py", "src/inverse_skills/operators/literals.py",
    "src/inverse_skills/operators/extractor.py", "src/inverse_skills/operators/handoff.py",
    "artifacts/press_reach_20261217/stage12/hole_spec.json",
    "artifacts/press_reach_20261217/stage12/stage1_operator.json",
    "artifacts/press_reach_20261217/stage12/stage2_plan.json",
]
out = Path("artifacts/press_home_20261218/frozen.json")
if out.exists():
    raise SystemExit(f"{out} exists")
out.write_text(json.dumps({"frozen_on": "2026-12-20", "stage": "calibration",
    "files": {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in FILES}}, indent=2))
print("wrote", out, len(FILES), "files")

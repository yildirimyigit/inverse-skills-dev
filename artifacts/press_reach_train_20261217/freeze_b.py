"""Writes frozen_b.json: the hashes of every file option B runs with (option A's, and its own). Run from the repository root."""
import hashlib, json
from pathlib import Path
from inverse_skills.envs import press_reach as pr
FILES = [
    "src/inverse_skills/envs/press_reach_env.py", "src/inverse_skills/envs/press_reach.py",
    "src/inverse_skills/envs/press_hole_env.py", "src/inverse_skills/envs/press_executive.py",
    "src/inverse_skills/envs/press_predicates.py", "src/inverse_skills/envs/press_primitives.py",
    "src/inverse_skills/envs/press_env.py", "src/inverse_skills/envs/press_domain.py",
    "src/inverse_skills/envs/press_skill_io.py",
    "src/inverse_skills/operators/hole_planner.py", "src/inverse_skills/operators/exact_hole_planner.py",
    "src/inverse_skills/operators/restoration.py", "src/inverse_skills/operators/literals.py",
    "src/inverse_skills/operators/extractor.py", "src/inverse_skills/operators/handoff.py",
    "scripts/press_reach_train.py", "scripts/press_stage3_train.py", "scripts/press_reach_queue.py",
    "scripts/press_reach_stage4.py", "scripts/press_stage4_execute.py",
    "scripts/press_stage0_common.py", "scripts/press_stage0b_common.py",
    "tests/test_press_reach_env.py",
    "artifacts/press_reach_20261217/stage12/hole_spec.json",
    "artifacts/press_reach_20261217/stage12/stage1_operator.json",
    "artifacts/press_reach_20261217/stage12/stage2_plan.json",
    # option B's own, and the video script
    "src/inverse_skills/envs/press_reach_curriculum.py", "scripts/press_reach_train_curriculum.py",
    "scripts/press_reach_curriculum_check.py", "tests/test_press_reach_curriculum.py",
    "scripts/press_reach_learned_video.py", "scripts/press_reach_video.py", "scripts/press_stage0c_video.py",
    "scripts/press_reach_feasibility.py",
    "artifacts/press_reach_train_20261217/B_precheck/precheck.json",
]
out = Path("artifacts/press_reach_train_20261217/frozen_b.json")
out.write_text(json.dumps({"frozen_on": "2026-12-17", "option": "B",
    "interface": {"wait_offset_m": list(map(float, pr.WAIT_OFFSET)), "near_radius_m": pr.NEAR_RADIUS, "step_m": list(pr.STEP),
                  "lead_xy_m": pr.LEAD_XY, "lead_z_m": pr.LEAD_Z, "hold": pr.HOLD, "horizon_decisions": pr.HORIZON},
    "files": {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in FILES}}, indent=2))
print("wrote", out, len(FILES), "files")

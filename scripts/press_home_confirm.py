"""SocketPress home correction: the confirmatory evaluation (artifacts/press_home_20261218/CONFIRM.md).

The reference controller (press_reach_clear.REFERENCE_LEAD_XY), scored with both home predicates, on fresh
scenes 9800-9849. The episodes are the drift diagnostic's (press_home_diagnostic), unchanged, run under the
reference controller only:
  scripted  the 21 drags per scene (the scripted stress test);
  learned   option A's 4 main and 4 fence-free runs, each with its selected checkpoint (SHA-256 checked),
            in the whole plan from the outside-plate handoff (Stage 4's "full" condition).

Run (one shard per process; refuses to overwrite):
  PYTHONNOUSERSITE=1 PYTHONPATH=scripts python scripts/press_home_confirm.py run --seeds 9800,...,9812 \
      --out artifacts/press_home_20261218/confirm/shard0.json
  PYTHONNOUSERSITE=1 PYTHONPATH=scripts python scripts/press_home_confirm.py analyze
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import press_home_diagnostic as dg
import press_reach_stage4 as r4
from inverse_skills.envs import press_reach as pr
from inverse_skills.envs import press_reach_home as prh
from inverse_skills.envs.press_hole_env import make_scene, policy_for
from inverse_skills.operators.literals import ROBUST_TRUE

FOLDER = Path("artifacts/press_home_20261218/confirm")
FROZEN = Path("artifacts/press_home_20261218/frozen_confirm.json")
SEEDS = tuple(range(9800, 9850))
CONTROLLER = "reference"
OPTION_A = Path("artifacts/press_reach_train_20261217/A")
RUNS = sorted(OPTION_A.glob("with_fences_seed*_*")) + sorted(OPTION_A.glob("fence_free_seed*_*"))
PREDICATES = dg.PREDICATES                       # original, tight

# The pass marks (CONFIRM.md §4), fixed before any run.
SOUND = dg.SOUND                                 # where the contract holds: 98% scripted, 95% learned (main runs)
MIN_HELD = dg.MIN_HELD                           # at least 50 scripted and 20 learned contract-held episodes
REFERENCE_MIN = 49                               # of the 50 no-drag scripted trials (H2's mark)
STAGE4_MIN = 40                                  # of 50, per main run: G robustly met, and stabilized


def check_frozen() -> None:
    for path, digest in json.loads(FROZEN.read_text())["files"].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{path} changed since the freeze")


def short(run: str) -> str:
    return run.split("_17")[0]


def run(seeds: list[int], out: Path) -> None:
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten")
    check_frozen()
    r4.check_frozen()
    t = dg.task()
    env = make_scene()
    started, rows, checkpoints = time.time(), [], {}
    with pr.bound():
        policies = {}
        for folder in RUNS:
            model, name, digest = r4.selected_model(folder)
            policies[folder.name] = policy_for(model, t.target)
            checkpoints[folder.name] = {"checkpoint": name, "sha256": digest}
        for seed in seeds:
            for theta, d in dg.grid():
                rows.append(dg.scripted_episode(env, t, seed, theta, d, CONTROLLER))
                print(dg.line(rows[-1]), flush=True)
            for name, policy in policies.items():
                rows.append(dg.learned_episode(env, t, seed, name, policy, CONTROLLER))
                print(dg.line(rows[-1]), flush=True)
    env.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"seeds": seeds, "controller": CONTROLLER, "grid": dg.grid(), "checkpoints": checkpoints,
                               "home_tight": prh.constants(), "minutes": round((time.time() - started) / 60, 1),
                               "rows": rows}, indent=1))
    print(f"wrote {out}")


# -- the analysis ---------------------------------------------------------------------------------------

def forward_ok(row: dict) -> bool:
    return bool(row["forward_again"] and row["forward_again"]["ok"])


def outcome(row: dict, predicate: str) -> str:
    """The first thing that went wrong, in the order the episode runs; "restored" if nothing did."""
    if not row["extracted"]:
        return "not extracted"
    if not row["stabilized"]:
        return "not stabilized"
    if not forward_ok(row):
        return "forward again failed"
    if not row["complete_goal"][predicate]["met"]:
        return "G unmet, physically restored"
    return "restored"


def per_run(rows: list[dict], predicate: str) -> dict:
    """Over all of a run's episodes, those the contract rejects included."""
    held = [r for r in rows if r["contract"][predicate]]
    out = {"episodes": len(rows),
           "contract_held": len(held),
           "complete_goal": sum(r["complete_goal"][predicate]["met"] for r in rows),
           "stabilized": sum(r["stabilized"] for r in rows),
           "forward_again": sum(forward_ok(r) for r in rows),
           "physically_restored": sum(dg.physically_restored(r) for r in rows),
           "restored": sum(dg.restored(r, predicate) for r in rows),
           "held_restored": sum(dg.restored(r, predicate) for r in held),
           "rejected_restored": sum(dg.restored(r, predicate) for r in rows if not r["contract"][predicate]),
           "outcomes": {}}
    for r in rows:
        key = outcome(r, predicate)
        out["outcomes"][key] = out["outcomes"].get(key, 0) + 1
    return out


def verdict(rows: list[dict], predicate: str) -> dict:
    out = {}
    for kind, rs in (("scripted", [r for r in rows if r["kind"] == "scripted"]),
                     ("learned", [r for r in rows if r["kind"] == "learned" and r["run"].startswith("with_fences")])):
        held = [r for r in rs if r["contract"][predicate]]
        n = len(held)
        assessable = n >= MIN_HELD[kind]
        physical = sum(dg.physically_restored(r) for r in held)
        restored = sum(dg.restored(r, predicate) for r in held)
        out[kind] = {"held": n, "physically_restored": physical, "restored": restored, "assessable": assessable,
                     "sound": assessable and physical >= SOUND[kind] * n,
                     "coherent": assessable and restored >= SOUND[kind] * n}
    reference = [r for r in rows if r["kind"] == "scripted" and r["drag_mm"] == 0]
    ok = sum(r["contract"][predicate] and dg.restored(r, predicate) for r in reference)
    out["reference"] = {"held_and_restored": ok, "of": len(reference), "ok": ok >= REFERENCE_MIN}
    out["sufficient"] = (all(out[k]["sound"] and out[k]["coherent"] for k in ("scripted", "learned"))
                         and out["reference"]["ok"])
    return out


def stage4_marks(summary: dict) -> dict:
    return {"complete_goal_at_least_40": summary["complete_goal"] >= STAGE4_MIN,
            "stabilized_at_least_40": summary["stabilized"] >= STAGE4_MIN}


def shift_range(rows: list[dict], where: str) -> list[float] | None:
    values = [r[where]["shift_linf_mm"] for r in rows]
    return [round(min(values), 2), round(max(values), 2)] if values else None


def unmet_literals(rows: list[dict], predicate: str) -> list[str]:
    return sorted({lit for r in rows for lit in r["complete_goal"][predicate]["unmet"]})


def analyze() -> None:
    out = FOLDER / "summary.json"
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten")
    shards = [json.loads(p.read_text()) for p in sorted(FOLDER.glob("shard*.json"))]
    rows = [r for s in shards for r in s["rows"]]
    seeds = sorted({r["seed"] for r in rows})
    record: dict = {"episodes": len(rows), "scenes": len(seeds), "controller": CONTROLLER,
                    "checkpoints": shards[0]["checkpoints"], "minutes_per_shard": [s["minutes"] for s in shards]}
    print(f"{len(rows)} episodes on {len(seeds)} scenes ({seeds[0]}-{seeds[-1]}), controller {CONTROLLER}")

    # 1. Where the executive reads in_region (the start, the press's start), the tightened one is robustly true.
    flagged = [(r["seed"], r["kind"], r.get("run"), r.get("theta_deg"), r.get("drag_mm")) for r in rows
               if any(v is not None and v < ROBUST_TRUE for v in (r["start_tight_home"], r["press_start_tight_home"]))]
    reads = sum(v is not None for r in rows for v in (r["start_tight_home"], r["press_start_tight_home"]))
    record["read_points"], record["read_points_not_robust"] = reads, flagged
    print(f"tightened in_region not robustly true where the executive reads it: {len(flagged)} episodes ({reads} reads)")

    # 2. Where the socket moves (horizontal, mm).
    record["phases"] = {}
    for label, rs in (("scripted", [r for r in rows if r["kind"] == "scripted"]),
                      ("main", [r for r in rows if r["kind"] == "learned" and r["run"].startswith("with_fences")]),
                      ("fence-free", [r for r in rows if r["kind"] == "learned" and r["run"].startswith("fence_free")])):
        ph = [p for r in rs if (p := dg.phases_of(r))]
        if ph:
            e, w = np.array([p["extract_mm"] for p in ph]), np.array([p["withdraw_mm"] for p in ph])
            record["phases"][label] = {"episodes": len(ph), "extract_median": float(np.median(e)),
                                       "extract_max": float(e.max()), "withdraw_median": float(np.median(w)),
                                       "withdraw_max": float(w.max())}
            print(f"  {label:10s} n={len(ph):4d}: during extract {np.median(e):.2f} / {e.max():.2f} mm, "
                  f"during withdraw {np.median(w):.2f} / {w.max():.2f} mm (median / max)")

    # 3. The scripted stress test, and each run, by predicate.
    groups = {"scripted": [r for r in rows if r["kind"] == "scripted"],
              "scripted, no drag": [r for r in rows if r["kind"] == "scripted" and r["drag_mm"] == 0]}
    for name in sorted({r["run"] for r in rows if r["kind"] == "learned"}, key=lambda n: (n.startswith("fence"), n)):
        groups[name] = [r for r in rows if r.get("run") == name]
    record["groups"] = {}
    for name, rs in groups.items():
        record["groups"][name] = {}
        print(f"\n{short(name)} ({len(rs)} episodes)")
        for predicate in PREDICATES:
            s = per_run(rs, predicate)
            failed_held = [r for r in rs if r["contract"][predicate] and not dg.restored(r, predicate)]
            only_goal = [r for r in rs if outcome(r, predicate) == "G unmet, physically restored"]
            s["held_but_not_restored"] = {"episodes": len(failed_held),
                                          "handoff_shift_mm": shift_range(failed_held, "handoff"),
                                          "end_shift_mm": shift_range(failed_held, "final")}
            s["g_unmet_physically_restored"] = {"episodes": len(only_goal), "unmet": unmet_literals(only_goal, predicate),
                                                "handoff_shift_mm": shift_range(only_goal, "handoff"),
                                                "end_shift_mm": shift_range(only_goal, "final")}
            if name.startswith("with_fences"):
                s["stage4_marks"] = stage4_marks(s)
            record["groups"][name][predicate] = s
            print(f"  {predicate:8s}: contract {s['contract_held']}/{s['episodes']}, G {s['complete_goal']}, stabilized "
                  f"{s['stabilized']}, forward again {s['forward_again']}, physically restored {s['physically_restored']}, "
                  f"restored {s['restored']} (held {s['held_restored']}/{s['contract_held']}, rejected "
                  f"{s['rejected_restored']}/{s['episodes'] - s['contract_held']})"
                  + (f" | Stage 4 marks {s['stage4_marks']}" if "stage4_marks" in s else ""))
            print(f"            outcomes {s['outcomes']}; held but not restored {s['held_but_not_restored']}; "
                  f"G unmet only {s['g_unmet_physically_restored']}")

    # 4. The verdicts (CONFIRM.md §4), with and without any episode flagged in 1.
    record["verdicts"] = {p: verdict(rows, p) for p in PREDICATES}
    if flagged:
        keep = [r for r in rows if (r["seed"], r["kind"], r.get("run"), r.get("theta_deg"), r.get("drag_mm")) not in flagged]
        record["verdicts_without_flagged"] = {p: verdict(keep, p) for p in PREDICATES}
    print("\nverdicts (A: the correction)")
    for predicate, v in record["verdicts"].items():
        print(f"  reference + {predicate:8s}: " + "; ".join(
            f"{k} held {v[k]['held']}, physically restored {v[k]['physically_restored']}, restored {v[k]['restored']}, "
            f"sound {v[k]['sound']}, coherent {v[k]['coherent']}" for k in ("scripted", "learned"))
            + f"; reference {v['reference']['held_and_restored']}/{v['reference']['of']}; SUFFICIENT {v['sufficient']}")
    print("Stage 4 marks per main run (B)")
    for name, by in record["groups"].items():
        if name.startswith("with_fences"):
            print(f"  {short(name)}: " + ", ".join(f"{p} {by[p]['stage4_marks']}" for p in PREDICATES))
    out.write_text(json.dumps(record, indent=1))
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], required=True)
    r.add_argument("--out", type=Path, required=True)
    sub.add_parser("analyze")
    args = ap.parse_args()
    if args.command == "run":
        run(args.seeds, args.out)
    else:
        analyze()


if __name__ == "__main__":
    main()

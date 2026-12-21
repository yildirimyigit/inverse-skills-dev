"""SocketPress home correction: the drift diagnostic (artifacts/press_home_20261218/DIAGNOSTIC.md).

Three controllers, run on the same episodes (press_reach_clear):
  keep       the domain's rule as it is: the left set-point keeps its last value, horizontal lead included;
  clear      when extract(peg,right) starts, the horizontal lead is cleared and the vertical target kept;
  reference  when extract(peg,right) starts, the horizontal lead is reset to the scripted reference press's
             (press_reach_clear.REFERENCE_LEAD_XY) and the vertical target kept.
Two home predicates, scored on the same states: the original in_region(socket,home) (20 mm, what the
executive runs with, as in option A) and the tightened one (press_reach_home, 8.5 mm). No executive
decision during or after the press reads in_region, so the physical run is the same under both; the
record checks that the two agree where the executive does read it (the start and the press's start).

Episodes, on each scene:
  scripted  the calibration's trial: the forward skill, grasp, approach, the scripted 8 mm press, a lateral
            drag of the left set-point (none once, then 4/8/12/16 mm toward 0/45/90/135/180 degrees), then
            the executive runs extract(peg,right) and withdraw(left);
  learned   option A's four main runs, each with its selected checkpoint, in the whole plan from the
            outside-plate handoff (Stage 4's "full" condition).
Recorded: the socket before and after every extract and withdraw call, the left set-point's lead, both
predicates' in_region, the contract at the handoff to extract, the executive's steps, stabilization
(rise <= 1 mm in the first lift) and, if the extraction and withdrawal worked, the forward skill again.

Run (one shard per process; refuses to overwrite):
  PYTHONNOUSERSITE=1 PYTHONPATH=scripts python scripts/press_home_diagnostic.py run --seeds 9700,...,9704 \
      --out artifacts/press_home_20261218/diagnostic/shard0.json
  PYTHONNOUSERSITE=1 PYTHONPATH=scripts python scripts/press_home_diagnostic.py analyze
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import press_home_calibrate as cal
import press_reach_stage4 as r4
import press_stage4_execute as s4
from inverse_skills.envs import press_domain as pdm
from inverse_skills.envs import press_executive as pex
from inverse_skills.envs import press_primitives as prim
from inverse_skills.envs import press_reach as pr
from inverse_skills.envs import press_reach_clear as prc
from inverse_skills.envs import press_reach_home as prh
from inverse_skills.envs.press_hole_env import load_spec, make_scene, policy_for
from inverse_skills.operators import hole_planner as hp
from inverse_skills.operators.hole_planner import spec_fences, spec_target
from inverse_skills.operators.literals import ROBUST_TRUE

FOLDER = Path("artifacts/press_home_20261218/diagnostic")
SEEDS = tuple(range(9700, 9720))
DIRECTIONS_DEG = (0, 45, 90, 135, 180)
DRAGS_MM = (4, 8, 12, 16)
RUNS = sorted(Path("artifacts/press_reach_train_20261217/A").glob("with_fences_seed*_*"))
CONTROLLERS = ("keep", "clear", "reference")
PREDICATES = ("original", "tight")
HOME = pdm.SOCKET_HOME
EXTRACT, WITHDRAW = r4.EXTRACT, "withdraw(left)"
TIGHT_HOME = prh.TightHomePredicate()

# The criteria (DIAGNOSTIC.md §4), fixed before any run.
SOUND = {"scripted": 0.98, "learned": 0.95}
MIN_HELD = {"scripted": 50, "learned": 20}
REFERENCE_MIN = 19                     # of the 20 no-drag scripted trials


def grid() -> list[tuple[int, int]]:
    return [(0, 0)] + [(theta, d) for d in DRAGS_MM for theta in DIRECTIONS_DEG]


@dataclass
class Task:
    target: object
    fences: list
    goal: tuple
    forward: object
    start: frozenset
    domain: object
    suffix: list


def task() -> Task:
    stage12 = r4.STAGE12
    spec = load_spec(stage12 / "hole_spec.json")
    goal = s4.goal_from_operator(stage12 / "stage1_operator.json")
    start = next(iter({frozenset(r["state"]) for r in json.loads((stage12 / "stage2_plan.json").read_text())["seeds"]}))
    domain = pdm.domain()
    planned = hp.plan(domain, start, *goal)
    if list(planned.actions) != spec["plan"]:
        raise SystemExit("the plan differs from the trained one")
    return Task(spec_target(spec), spec_fences(spec), goal, s4.forward_effects(stage12 / "stage1_operator.json"),
                start, domain, [s for s in planned.steps if s.name in (EXTRACT, WITHDRAW)])


def tight_from_shift(shift_mm: float) -> float:
    """The tightened in_region score for a largest per-axis displacement (the predicate's own formula)."""
    return 0.5 * (1 + math.tanh((prh.HOME_HALF - shift_mm / 1000) / prh.HOME_TEMP))


def state(env, obs) -> dict:
    m = cal.measured(env, obs)                   # displacement, tilt, lead, scores (original predicate)
    m["tight_home"] = TIGHT_HOME.evaluate(prim.obs_to_scene(obs)).score
    return m


@contextlib.contextmanager
def watched():
    """The state before and after every extract(peg,right) and withdraw(left) call. What runs is unchanged."""
    record = {"extract": [], "withdraw": []}
    saved = {EXTRACT: pex.PRIMITIVES[EXTRACT], WITHDRAW: pex.PRIMITIVES[WITHDRAW]}

    def watch(name, key):
        inner = saved[name]

        def run(env, obs):
            before = state(env, obs)
            obs = inner(env, obs)
            record[key].append({"before": before, "after": state(env, obs)})
            return obs
        return run

    pex.PRIMITIVES[EXTRACT], pex.PRIMITIVES[WITHDRAW] = watch(EXTRACT, "extract"), watch(WITHDRAW, "withdraw")
    try:
        yield record
    finally:
        pex.PRIMITIVES.update(saved)


def controller(name: str):
    if name == "keep":
        return contextlib.nullcontext()
    return prc.bound((0.0, 0.0) if name == "clear" else prc.REFERENCE_LEAD_XY)


def contract_held(m: dict, t: Task, predicate: str) -> bool:
    scores = dict(m["scores"])
    if predicate == "tight":
        scores[HOME] = m["tight_home"]
    return t.target.robustly_holds(scores[t.target.atom]) and all(f.robustly_holds(scores[f.atom]) for f in t.fences)


def finish(env, obs, row: dict, report, phases: dict, record: dict, t: Task, handoff: dict, planned: int) -> dict:
    steps = report.to_dict()["steps"]
    final = report.final_scores
    end = state(env, obs)
    row.update(steps=steps, extract_calls=phases["extract"], withdraw_calls=phases["withdraw"], handoff=handoff, final=end)
    row["contract"] = {p: contract_held(handoff, t, p) for p in PREDICATES}
    row["complete_goal"] = {"original": s4.judged(t.goal, final),
                            "tight": s4.judged(t.goal, {**final, HOME: end["tight_home"]})}
    row["goal_without_home"] = s4.judged(([a for a in t.goal[0] if a != HOME], t.goal[1]), final)
    row["all_steps_ok"] = len(steps) == planned and all(s["ok"] for s in steps)
    first = s4.first_extraction(record)
    row["first_extraction"] = first
    row["stabilized"] = bool(first and first["stabilized"])
    row["extracted"] = row["all_steps_ok"] and row["goal_without_home"]["met"]
    row["forward_again"] = s4.forward_again(env, obs, t.forward) if row["extracted"] else None
    return row


def scripted_episode(env, t: Task, seed: int, theta: int, d: int, ctrl: str) -> dict:
    obs, rerolls = s4.inserted(env, seed, t.start, t.forward)
    row = {"kind": "scripted", "seed": seed, "theta_deg": theta, "drag_mm": d, "controller": ctrl,
           "forward_rerolls": rerolls, "start_tight_home": TIGHT_HOME.evaluate(prim.obs_to_scene(obs)).score}
    obs = prim.grasp(env, obs)
    obs = pr.approach(env, obs)
    row["press_start_tight_home"] = TIGHT_HOME.evaluate(prim.obs_to_scene(obs)).score
    obs, row["touched"] = pr.scripted_press(env, obs, r4.D_REF)
    obs = cal.drag(env, obs, theta, d)
    handoff = state(env, obs)
    with controller(ctrl), watched() as phases, r4.recording() as record:
        obs, report = pex.execute_plan(env, obs, t.suffix, goal=t.goal, domain=t.domain, learned={})
    return finish(env, obs, row, report, phases, record, t, handoff, len(t.suffix))


def learned_episode(env, t: Task, seed: int, run: str, policy, ctrl: str) -> dict:
    obs, rerolls = s4.inserted(env, seed, t.start, t.forward)
    row = {"kind": "learned", "seed": seed, "run": run, "controller": ctrl, "forward_rerolls": rerolls,
           "start_tight_home": TIGHT_HOME.evaluate(prim.obs_to_scene(obs)).score}
    planned = hp.plan(t.domain, hp.symbolic_state(pex.scores(obs)), *t.goal, max_delegated=2)
    steps = list(planned.steps) if planned else []
    row["plan"] = [s.name for s in steps]
    with controller(ctrl), watched() as phases, r4.recording() as record:
        obs, report = pex.execute_plan(env, obs, steps, goal=t.goal, domain=t.domain, learned={t.target: policy})
    row["learned_execution"] = s4.learned_execution(record, t.target, t.fences)
    row["press_start_tight_home"] = (tight_from_shift(record["attempts"][0][0]["socket_shift_mm"])
                                     if record["attempts"] else None)
    # The handoff to extract: the state extract started from; if it never started, the state the
    # executive stopped in (nothing moved after the press).
    handoff = phases["extract"][0]["before"] if phases["extract"] else state(env, obs)
    return finish(env, obs, row, report, phases, record, t, handoff, len(steps))


def line(row: dict) -> str:
    name = (f"drag {row['theta_deg']:3d}/{row['drag_mm']:2d}" if row["kind"] == "scripted"
            else row["run"].split("_17")[0].replace("with_fences_", ""))
    again = row["forward_again"]
    return (f"{row['seed']} {row['controller']:5s} {name:14s} handoff {row['handoff']['shift_linf_mm']:5.1f} mm "
            f"end {row['final']['shift_linf_mm']:5.1f} mm | contract o/t {row['contract']['original']!s:5}/"
            f"{row['contract']['tight']!s:5} extracted {row['extracted']!s:5} stabilized {row['stabilized']!s:5} "
            f"forward again {'-' if again is None else again['ok']!s:5} goal o/t {row['complete_goal']['original']['met']!s:5}/"
            f"{row['complete_goal']['tight']['met']!s:5}")


def run(seeds: list[int], out: Path) -> None:
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten")
    r4.check_frozen()
    t = task()
    env = make_scene()
    started, rows, checkpoints = time.time(), [], {}
    with pr.bound():
        policies = {}
        for folder in RUNS:
            model, name, digest = r4.selected_model(folder)
            policies[folder.name] = policy_for(model, t.target)
            checkpoints[folder.name] = {"checkpoint": name, "sha256": digest}
        for seed in seeds:
            for ctrl in CONTROLLERS:
                for theta, d in grid():
                    rows.append(scripted_episode(env, t, seed, theta, d, ctrl))
                    print(line(rows[-1]), flush=True)
                for name, policy in policies.items():
                    rows.append(learned_episode(env, t, seed, name, policy, ctrl))
                    print(line(rows[-1]), flush=True)
    env.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"seeds": seeds, "grid": grid(), "checkpoints": checkpoints, "home_tight": prh.constants(),
                               "minutes": round((time.time() - started) / 60, 1), "rows": rows}, indent=1))
    print(f"wrote {out}")


# -- the analysis ---------------------------------------------------------------------------------------

def physically_restored(row: dict) -> bool:
    return row["extracted"] and row["stabilized"] and bool(row["forward_again"] and row["forward_again"]["ok"])


def restored(row: dict, predicate: str) -> bool:
    return row["complete_goal"][predicate]["met"] and physically_restored(row)


def xy(m: dict) -> np.ndarray:
    return np.asarray(m["shift_mm"][:2])


def phases_of(row: dict) -> dict | None:
    """Horizontal socket movement during extract (all its calls) and during withdraw, in mm."""
    if not row["extract_calls"] or not row["withdraw_calls"]:
        return None
    first, last, w = row["extract_calls"][0], row["extract_calls"][-1], row["withdraw_calls"][0]
    return {"lead_mm": float(np.linalg.norm(first["before"]["lead_mm"][:2])),
            "extract_mm": float(np.linalg.norm(xy(last["after"]) - xy(first["before"]))),
            "withdraw_mm": float(np.linalg.norm(xy(w["after"]) - xy(w["before"])))}


def rate(k: int, n: int) -> str:
    return f"{k}/{n}" + (f" ({100 * k / n:.0f}%)" if n else "")


def table(rows: list[dict], ctrl: str, predicate: str) -> dict:
    rs = [r for r in rows if r["controller"] == ctrl]
    held = [r for r in rs if r["contract"][predicate]]
    return {"episodes": len(rs),
            "extracted": sum(r["extracted"] for r in rs),
            "stabilized": sum(r["stabilized"] for r in rs),
            "forward_again": sum(bool(r["forward_again"] and r["forward_again"]["ok"]) for r in rs),
            "physically_restored": sum(physically_restored(r) for r in rs),
            "contract_held": len(held),
            "complete_goal": sum(r["complete_goal"][predicate]["met"] for r in rs),
            "restored": sum(restored(r, predicate) for r in rs),
            "held_physically_restored": sum(physically_restored(r) for r in held),
            "held_restored": sum(restored(r, predicate) for r in held),
            "goal_met_forward_failed": sum(r["complete_goal"][predicate]["met"] and r["extracted"] and r["stabilized"]
                                           and not (r["forward_again"] and r["forward_again"]["ok"]) for r in rs),
            "physical_failures_rejected": sum(not physically_restored(r) and not r["contract"][predicate] for r in rs),
            "physical_failures": sum(not physically_restored(r) for r in rs)}


def verdict(rows: list[dict], ctrl: str, predicate: str) -> dict:
    out = {}
    for kind in ("scripted", "learned"):
        t = table([r for r in rows if r["kind"] == kind], ctrl, predicate)
        n = t["contract_held"]
        assessable = n >= MIN_HELD[kind]
        out[kind] = {"held": n, "assessable": assessable,
                     "sound": assessable and t["held_physically_restored"] >= SOUND[kind] * n,
                     "coherent": assessable and t["held_restored"] >= SOUND[kind] * n}
    reference = [r for r in rows if r["kind"] == "scripted" and r["drag_mm"] == 0 and r["controller"] == ctrl]
    ok = sum(r["contract"][predicate] and restored(r, predicate) for r in reference)
    out["reference"] = {"held_and_restored": ok, "of": len(reference), "ok": ok >= REFERENCE_MIN}
    out["sufficient"] = all(out[k]["sound"] and out[k]["coherent"] for k in ("scripted", "learned")) and out["reference"]["ok"]
    return out


def analyze() -> None:
    out = FOLDER / "summary.json"
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten")
    rows = [r for shard in sorted(FOLDER.glob("shard*.json")) for r in json.loads(shard.read_text())["rows"]]
    record: dict = {"episodes": len(rows)}

    # 1. The pairing: both controllers ran the same episode up to extract.
    def key(r):
        return (r["seed"], r["kind"], r.get("theta_deg"), r.get("drag_mm"), r.get("run"))
    pairs: dict = {}
    for r in rows:
        pairs.setdefault(key(r), {})[r["controller"]] = r
    diffs = [float(np.max(np.abs(np.asarray(p["keep"]["handoff"]["shift_mm"]) - np.asarray(p[c]["handoff"]["shift_mm"]))))
             for p in pairs.values() for c in CONTROLLERS[1:] if len(p) == len(CONTROLLERS)]
    record["pairing_max_handoff_difference_mm"] = max(diffs)
    print(f"{len(rows)} episodes, {len(diffs)} pairs with keep; largest handoff difference between the controllers "
          f"{max(diffs):.4f} mm")

    # 2. Where the executive reads in_region (the start, the press's start), the predicates agree.
    reads = [v for r in rows for v in (r["start_tight_home"], r["press_start_tight_home"]) if v is not None]
    record["tight_home_not_robust_where_read"] = sum(v < ROBUST_TRUE for v in reads)
    print(f"tightened in_region not robustly true where the executive reads it: {record['tight_home_not_robust_where_read']}"
          f" of {len(reads)}")

    # 3. Where the socket moves: extract or withdraw.
    record["phases"] = {}
    print("\nhorizontal socket movement (mm), median / max, episodes where both steps ran")
    for kind in ("scripted", "learned"):
        for ctrl in CONTROLLERS:
            ph = [p for r in rows if r["kind"] == kind and r["controller"] == ctrl and (p := phases_of(r))]
            e, w = np.array([p["extract_mm"] for p in ph]), np.array([p["withdraw_mm"] for p in ph])
            record["phases"][f"{kind}/{ctrl}"] = {"episodes": len(ph), "extract_median": float(np.median(e)),
                                                  "extract_max": float(e.max()), "withdraw_median": float(np.median(w)),
                                                  "withdraw_max": float(w.max())}
            print(f"  {kind:8s} {ctrl:5s} n={len(ph):3d}: during extract {np.median(e):.2f} / {e.max():.2f}, "
                  f"during withdraw {np.median(w):.2f} / {w.max():.2f}")
    print("  scripted, by the horizontal lead at the handoff:")
    for lo, hi in ((0, 6), (6, 10), (10, 15), (15, 30)):
        cells = []
        for ctrl in CONTROLLERS:
            ph = [p for r in rows if r["kind"] == "scripted" and r["controller"] == ctrl and (p := phases_of(r))
                  and lo <= p["lead_mm"] < hi]
            if ph:
                cells.append(f"{ctrl} n={len(ph):3d} extract {np.median([p['extract_mm'] for p in ph]):.2f} / "
                             f"{max(p['extract_mm'] for p in ph):.2f}")
        print(f"    lead {lo:2d}-{hi:2d} mm: " + "; ".join(cells))

    # 4. The two controllers by the two predicates.
    record["tables"], record["verdicts"] = {}, {}
    for kind in ("scripted", "learned"):
        print(f"\n{kind}")
        for ctrl in CONTROLLERS:
            for predicate in PREDICATES:
                t = table([r for r in rows if r["kind"] == kind], ctrl, predicate)
                record["tables"][f"{kind}/{ctrl}/{predicate}"] = t
                print(f"  {ctrl:5s} {predicate:8s}: extracted {rate(t['extracted'], t['episodes'])}, stabilized "
                      f"{t['stabilized']}, forward again {t['forward_again']}, physically restored {t['physically_restored']}"
                      f" | contract {t['contract_held']}, of those physically restored {rate(t['held_physically_restored'], t['contract_held'])},"
                      f" restored {rate(t['held_restored'], t['contract_held'])} | complete goal {t['complete_goal']},"
                      f" goal met but forward failed {t['goal_met_forward_failed']}, physical failures rejected "
                      f"{t['physical_failures_rejected']}/{t['physical_failures']}")
    print("\nlearned, per run (contract held / restored where held)")
    for name in sorted({r["run"] for r in rows if r["kind"] == "learned"}):
        cells = []
        for ctrl in CONTROLLERS:
            for predicate in PREDICATES:
                t = table([r for r in rows if r.get("run") == name], ctrl, predicate)
                record["tables"][f"{name}/{ctrl}/{predicate}"] = t
                cells.append(f"{ctrl}/{predicate} {t['contract_held']:2d}/{t['held_restored']:2d}")
        print(f"  {name.split('_17')[0]}: " + ", ".join(cells))

    # 5. The criteria (DIAGNOSTIC.md §4).
    print("\nverdicts")
    for ctrl in CONTROLLERS:
        for predicate in PREDICATES:
            v = verdict(rows, ctrl, predicate)
            record["verdicts"][f"{ctrl}/{predicate}"] = v
            print(f"  {ctrl:5s} {predicate:8s}: " + "; ".join(
                f"{k} held {v[k]['held']} sound {v[k]['sound']} coherent {v[k]['coherent']}" for k in ("scripted", "learned"))
                + f"; reference {v['reference']['held_and_restored']}/{v['reference']['of']}; SUFFICIENT {v['sufficient']}")
    order = [("keep", "original", "no correction"), ("clear", "original", "clear only"),
             ("reference", "original", "reference only"), ("keep", "tight", "the tightened predicate only"),
             ("clear", "tight", "clear and the tightened predicate"),
             ("reference", "tight", "reference and the tightened predicate")]
    record["sufficient"] = [label for c, p, label in order if record["verdicts"][f"{c}/{p}"]["sufficient"]]
    print(f"\nsufficient, smallest first: {record['sufficient'] or 'none'}")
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

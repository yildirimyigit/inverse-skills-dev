"""SocketPress home correction: why H1 and H4 failed (a descriptive analysis, written after H1-H4 ran;
artifacts/press_home_20261218/REPORT.md §4). It reads saved records only and runs no simulation.

  * H1 and H4: for each trial where the corrected contract held but the goal was not restored, the
    socket's displacement before extract and at the end, and which part of "restored" failed;
  * the calibration and H1 together: how far the socket moves during extract + withdraw, against the
    left set-point's horizontal lead when extract starts.

The H4 records keep the in_region score at the end, not the displacement; the displacement is recovered
by inverting the tightened score: shift = HOME_HALF - HOME_TEMP * atanh(2 V - 1).

Writes artifacts/press_home_20261218/feasibility/drift.json (refuses to overwrite) and prints the tables.
Run: PYTHONNOUSERSITE=1 python scripts/press_home_drift.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from inverse_skills.envs import press_reach_home as prh

FOLDER = Path("artifacts/press_home_20261218")
HOME = "in_region(socket,home)"
LEAD_BINS_MM = ((0, 3), (3, 6), (6, 10), (10, 15), (15, 26))


def shift_from_score(score: float) -> float:
    """The largest per-axis displacement (mm) that gives this tightened in_region score."""
    score = min(max(score, 1e-12), 1 - 1e-12)
    return 1000 * (prh.HOME_HALF - prh.HOME_TEMP * math.atanh(2 * score - 1))


def h1_failures() -> list[dict]:
    rows = json.loads((FOLDER / "feasibility" / "h1.json").read_text())["rows"]
    out = []
    for r in rows:
        if r["contract"] and not r["restored"]:
            again = r["forward_again"]
            out.append({"seed": r["seed"], "theta_deg": r["theta_deg"], "drag_mm": r["drag_mm"],
                        "before_extract_mm": r["before_extract"]["shift_linf_mm"], "end_mm": r["final"]["shift_linf_mm"],
                        "home_at_end": r["final"]["scores"][HOME], "unmet": r["complete_goal"]["unmet"],
                        "stabilized": r["first_extraction"]["stabilized"], "forward_again": bool(again and again["ok"])})
    return out


def h4_outcomes(seed: int) -> dict:
    rows = json.loads((FOLDER / "feasibility" / f"h4_with_fences_seed{seed}.json").read_text())["conditions"]["full"]["rows"]
    held, failures, not_held = 0, [], {}
    for r in rows:
        learned = r["learned_execution"]
        if not (learned["target_at_end"] and not learned["fences_not_held_at_end"]):
            key = ", ".join(learned["fences_not_held_at_end"]) or "target"
            not_held[key] = not_held.get(key, 0) + 1
            continue
        held += 1
        first, again = r.get("first_extraction"), r.get("forward_again")
        if r["complete_goal"]["met"] and first and first["stabilized"] and again and again["ok"]:
            continue
        failures.append({"seed": r["seed"], "before_extract_mm": first["before"]["socket_shift_mm"] if first else None,
                         "end_mm": shift_from_score(r["final_scores"][HOME]), "home_at_end": r["final_scores"][HOME],
                         "unmet": r["complete_goal"]["unmet"], "stabilized": bool(first and first["stabilized"])})
    return {"contract_held": held, "not_held": not_held, "held_but_not_restored": failures}


def lead_and_drift() -> list[dict]:
    rows = json.loads((FOLDER / "feasibility" / "h1.json").read_text())["rows"]
    for shard in sorted((FOLDER / "calibration").glob("shard*.json")):
        rows += json.loads(shard.read_text())["rows"]
    points = []
    for r in rows:
        if not (r["valid_press_state"] and r["extraction_ok"]):
            continue
        before, end = r["before_extract"], r["final"]
        lead = np.asarray(before["lead_mm"][:2])
        drift = np.asarray(end["shift_mm"][:2]) - np.asarray(before["shift_mm"][:2])
        points.append((float(np.linalg.norm(lead)), float(np.linalg.norm(drift)),
                       float(lead @ drift / (np.linalg.norm(lead) * np.linalg.norm(drift) + 1e-9))))
    p = np.asarray(points)
    table = []
    for lo, hi in LEAD_BINS_MM:
        m = (p[:, 0] >= lo) & (p[:, 0] < hi)
        if m.any():
            table.append({"lead_mm": [lo, hi], "trials": int(m.sum()), "drift_median_mm": float(np.median(p[m, 1])),
                          "drift_max_mm": float(p[m, 1].max()), "cos_lead_drift_median": float(np.median(p[m, 2]))})
    return table, float(np.corrcoef(p[:, 0], p[:, 1])[0, 1]), len(p)


def main() -> None:
    out = FOLDER / "feasibility" / "drift.json"
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten")
    h1 = h1_failures()
    print(f"H1: {len(h1)} trials with the corrected contract held and not restored")
    for f in h1:
        print(f"  {f['seed']} theta {f['theta_deg']:3d} drag {f['drag_mm']:2d}: before {f['before_extract_mm']:4.1f} mm, "
              f"end {f['end_mm']:4.1f} mm (home {f['home_at_end']:.2f}); unmet {f['unmet']}; "
              f"stabilized {f['stabilized']}, forward again {f['forward_again']}")
    h4 = {seed: h4_outcomes(seed) for seed in range(4)}
    for seed, o in h4.items():
        print(f"H4 main seed {seed}: contract held {o['contract_held']}/25; not held {o['not_held']}")
        for f in o["held_but_not_restored"]:
            print(f"  {f['seed']}: before {f['before_extract_mm']:4.1f} mm, end {f['end_mm']:4.1f} mm "
                  f"(home {f['home_at_end']:.2f}); unmet {f['unmet']}; stabilized {f['stabilized']}")
    table, corr, n = lead_and_drift()
    print(f"\n{n} valid extracted trials (calibration + H1): the left set-point's horizontal lead when extract "
          f"starts, and how far the socket moves horizontally during extract + withdraw (correlation {corr:.2f})")
    for t in table:
        print(f"  lead {t['lead_mm'][0]:2d}-{t['lead_mm'][1]:2d} mm: {t['trials']:3d} trials, drift median "
              f"{t['drift_median_mm']:.2f} mm, max {t['drift_max_mm']:.2f} mm, cos(lead, drift) median {t['cos_lead_drift_median']:.2f}")
    out.write_text(json.dumps({"h1": h1, "h4": h4, "lead_and_drift": table, "correlation": corr, "trials": n}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

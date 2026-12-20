"""The socket-at-home calibration: merge the shards and apply the decision rule fixed in
artifacts/press_home_20261218/PROTOCOL.md section 4.

  s_fail      among valid trials, the smallest displacement (largest per-axis) at which a skill failed:
              the extraction (displacement before extract), or the forward skill run again after a
              working extraction (displacement at the end state, just before it)
  correction  half-width = s_fail rounded down to 0.5 mm, temperature = half-width / 2;
              robustly true up to 0.653 x the half-width (score 0.8)
  not enough  no valid trial fails, or the robust bound is below the largest no-drag displacement
              (before extract or at the end state)

Writes artifacts/press_home_20261218/calibration/values.json (refuses to overwrite) and prints the table.
Run: PYTHONNOUSERSITE=1 python scripts/press_home_analyze.py
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

FOLDER = Path("artifacts/press_home_20261218/calibration")
ROBUST_MARGIN = math.atanh(2 * 0.8 - 1)          # score 0.8 at margin / temperature = 0.693


def main() -> None:
    out = FOLDER / "values.json"
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten")
    rows = [r for shard in sorted(FOLDER.glob("shard*.json")) for r in json.loads(shard.read_text())["rows"]]
    valid = [r for r in rows if r["valid_press_state"]]
    shift = lambda r: r["before_extract"]["shift_linf_mm"]
    shift_end = lambda r: r["final"]["shift_linf_mm"]
    failures = sorted([(shift(r), "extraction", r) for r in valid if not r["extraction_ok"]]
                      + [(shift_end(r), "forward again", r) for r in valid
                         if r["extraction_ok"] and not r["forward_again"]["ok"]], key=lambda f: f[0])
    no_drag = [m(r) for r in rows if r["drag_mm"] == 0 for m in (shift, shift_end)]

    print(f"{len(rows)} trials, {len(valid)} in a valid press state; of those, "
          f"{sum(f[1] == 'extraction' for f in failures)} failed to extract and "
          f"{sum(f[1] == 'forward again' for f in failures)} extracted but failed the forward skill again")
    print("\ndisplacement before extract (mm)   valid trials   extraction worked")
    bins = defaultdict(lambda: [0, 0])
    for r in valid:
        b = bins[int(shift(r))]
        b[0] += 1
        b[1] += r["extraction_ok"]
    for k in sorted(bins):
        print(f"  {k:2d}-{k + 1:<2d}                             {bins[k][0]:4d}           {bins[k][1]:4d}")
    print("\ndisplacement at the end state (mm)  extracted      forward skill again worked")
    bins = defaultdict(lambda: [0, 0])
    for r in valid:
        if r["extraction_ok"]:
            b = bins[int(shift_end(r))]
            b[0] += 1
            b[1] += r["forward_again"]["ok"]
    for k in sorted(bins):
        print(f"  {k:2d}-{k + 1:<2d}                             {bins[k][0]:4d}           {bins[k][1]:4d}")
    print("\nby direction (valid trials): direction  trials  failed  largest worked  smallest failed (mm)")
    for theta in sorted({r["theta_deg"] for r in rows}):
        v = [r for r in valid if r["theta_deg"] == theta]
        ok = [shift(r) for r in v if r["extraction_ok"]]
        bad = [shift(r) for r in v if not r["extraction_ok"]]
        print(f"  {theta:3d}  {len(v):4d}  {len(bad):4d}  {max(ok, default=float('nan')):6.2f}  "
              f"{min(bad, default=float('nan')):6.2f}")

    record = {"trials": len(rows), "valid": len(valid),
              "valid_failed_extraction": sum(f[1] == "extraction" for f in failures),
              "valid_failed_forward_again": sum(f[1] == "forward again" for f in failures),
              "no_drag_max_shift_mm": max(no_drag), "invalid_reasons": invalid_reasons(rows),
              "largest_displacement_both_skills_worked_mm": max(
                  (shift(r) for r in valid if r["extraction_ok"] and r["forward_again"]["ok"]), default=None)}
    if not failures:
        record["verdict"] = "not enough: no valid trial failed; the displacement does not explain Stage 4"
    else:
        s_fail, kind, first = failures[0]
        half = math.floor(s_fail * 2) / 2
        temp = half / 2
        robust = half - ROBUST_MARGIN * temp
        record.update(s_fail_mm=s_fail, s_fail_skill=kind,
                      s_fail_trial={k: first[k] for k in ("seed", "theta_deg", "drag_mm")},
                      half_width_mm=half, temperature_mm=temp, robust_true_up_to_mm=round(robust, 3),
                      robust_false_from_mm=round(half + ROBUST_MARGIN * temp, 3),
                      valid_worked_up_to_robust=sum(r["extraction_ok"] for r in valid if shift(r) <= robust),
                      valid_up_to_robust=sum(shift(r) <= robust for r in valid))
        record["verdict"] = ("not enough: the corrected predicate would reject the no-drag reference"
                             if robust < max(no_drag) else "correction")
    out.write_text(json.dumps(record, indent=2))
    print("\n" + json.dumps(record, indent=2))


def invalid_reasons(rows) -> dict:
    """Which literal kept a trial out of the valid set (more than one may count)."""
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        if r["valid_press_state"]:
            continue
        s = r["before_extract"]["scores"]
        for atom in ("pressing(socket,left)", "grasped(peg,right)", "in_socket(peg)", "tcp_near(socket,left)"):
            if s[atom] < 0.8:
                counts[atom] += 1
    return dict(counts)


if __name__ == "__main__":
    main()

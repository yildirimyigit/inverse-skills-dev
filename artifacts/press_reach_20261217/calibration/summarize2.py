import json, glob, collections
for path in sorted(glob.glob("explore2_K*_8010-8029.jsonl")):
    rows = [json.loads(l) for l in open(path)]
    n = len(rows)
    stops = [r for r in rows if r["stop"] is not None]
    valid = [r for r in stops if r["contract_valid"]]
    broken = collections.Counter(a for r in rows for a, v in r["broken_steps"].items() if v > 0)
    unheld = collections.Counter(a for r in stops for a, v in r["fences_held_at_stop"].items() if not v)
    print(f"{path.split('_')[1]} n={n} handoff_near_ok={sum(r['handoff_near']>=0.8 for r in rows)} reach={sum(r['reached_zone'] for r in rows)/n:.3f} "
          f"contact={sum(r['contact'] for r in rows)/n:.3f} contact_zone={sum(r['contact_in_zone'] for r in rows)/n:.3f} "
          f"target={len(stops)/n:.3f} valid={len(valid)/n:.3f} ({len(valid)}) | fence broken at some step: {dict(broken)} | unheld at stop {dict(unheld)} "
          f"| lifts ok {sum(r['lift']['restored'] and r['lift']['stabilized'] for r in valid)}/{len(valid)} | peg>1N {sum(r['max_left_on_peg']>1 for r in rows)} right>1N {sum(r['max_left_on_right']>1 for r in rows)} "
          f"| stop steps {sorted(r['stop'] for r in valid)}")

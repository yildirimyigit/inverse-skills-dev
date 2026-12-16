# SocketPress Stage 4 videos (local only; not in git)

Made by `scripts/press_stage4_video.py`, on test scene 7200, a choice fixed in PROTOCOL.md §6 before any
result:

```
PYTHONNOUSERSITE=1 PYTHONPATH=scripts python scripts/press_stage4_video.py \
  --main artifacts/press_stage34_20261216/stage3/with_fences_seed0_1797439411 \
  --fence-free artifacts/press_stage34_20261216/stage3/fence_free_seed0_1797442690 \
  --records artifacts/press_stage34_20261216/stage4/{with_fences_seed0,scripted,baselines}.json
```

Its output is in `logs/stage4_video.log`, which stays local.

| File | SHA-256 | What |
|---|---|---|
| `learned_forward_inverse_seed7200.mp4` | `26a994e88f6d5e3b11daf65ca6890ccc72c20452cc11afe5ee6dd8a9461f7a5b` | 14.8 s, 640×480, 20 fps. From the reset, with the peg in the right hand: the forward skill (SCRIPTED); then the planned inverse run by the press executive, `grasp → approach → LEARNED press → extract → withdraw`; then the forward skill again. The press is the main run's (with fences), SAC seed 0, selected checkpoint (2,500 interactions). |
| `learned_forward_inverse_seed7200_sheet.png` | `c0cbce3f0325a929f6ab3cc07501ab81b22df5f271971705a54459373168b4b3` | one still at the end of each step |
| `comparison_seed7200.mp4` | `2ed939ecd3d1d81bc9d379d767feaeb1efb9be5db92c4a6aff4270f8390feb5f` | 6.4 s, 1280×960, 20 fps, 2×2 grid, starting after `approach` (or after `grasp`, unsupported). The four panels are listed below. Each panel shows its press, then the lift at half speed; the lifts start together. |
| `comparison_seed7200_sheet.png` | `eb54083637aeb158990b3dc2162fad865484b91c2135e727b6f464becbf17fa7` | each panel at its largest rise |

The four comparison panels:
- **top left:** SCRIPTED, unsupported extraction, with no left hand;
- **top right:** SCRIPTED, Stage 0's 8 mm press;
- **bottom left:** LEARNED, the main run's press, seed 0;
- **bottom right:** LEARNED, the fence-free run's press, seed 0.

**What every frame shows:**
- whether it is LEARNED or SCRIPTED;
- which arm acts, and what the other arm does;
- the six predicate scores, in green once robustly true;
- the press force that `pressing` reads;
- the socket's rise now, its largest rise in the current step, its sideways shift and its tilt.

**Checked against the Stage 4 records of scene 7200** (from the log):

| | Video | Record |
|---|---|---|
| Learned run | complete goal met; rise 0.0 mm (stabilized); forward again | `with_fences_seed0.json` "full": complete goal met; rise 0.0 mm |
| Unsupported | rise 147.42 mm | `baselines.json` "unsupported": 147.42 mm |
| Scripted | rise 0.0 mm | `scripted.json` "scripted": 0.0 mm |
| Learned, main | rise 0.0 mm | (the "full" record above) |
| Learned, fence-free | rise 0.0 mm | the main run's: its weights are identical (REPORT §3) |

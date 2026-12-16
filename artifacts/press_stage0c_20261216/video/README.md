# Stage 0c videos: the final Stage 0c configuration, scene 6500, SCRIPTED only

No learned skill exists yet. Every motion in these videos is scripted, and every frame says so.

| File | Content |
|---|---|
| `socketpress_scripted_seed6500.mp4` (15.9 s, 640 × 480, 20 fps) | From the reset, with the peg already in the right hand. **Forward** (right arm): insert, open, rise. **Inverse:** grasp(peg,right) (right arm), approach(socket,left) to 5 mm above the plate (left arm), the scripted 8 mm press standing in for the learned skill (left arm), extract(peg,right) (right arm, while the left arm keeps its set-point), withdraw(left) (left arm). Then the **forward skill again** from the restored state. |
| `socketpress_scripted_seed6500_sheet.png` | One still at the end of each of those 8 phases. |
| `support_comparison_seed6500.mp4` (5.0 s, 1280 × 960, 20 fps, the lift at half speed) | The same `extract(peg,right)` from four handoffs, in a 2 × 2 grid. Top left: **S0**, no support (left hand at rest). Top right: **S1**, the hand hovering 5 mm above the plate, with no press. Bottom left: **S2**, passive contact (resting on the plate, set-point at the touch). Bottom right: **S3**, the active 8 mm press. |
| `support_comparison_seed6500_sheet.png` | Each panel at its largest socket rise. |

**What every frame shows:**
- what is filmed (SCRIPTED, and the step);
- in orange, which arm is acting and what the other arm does;
- the six predicate scores, green once robustly true (≥ 0.8);
- the press force as `pressing` reads it;
- the socket's rise now and the largest rise in the current step, its sideways shift from home, and
  its tilt.

**Checked against the evaluation.** The script compares each filmed run with the evaluation's
record of scene 6500, and they match.
- **Video 1:** restored, a rise of 0.0 mm during `extract`, and the forward skill works again
  (E12).
- **Video 2:** the largest rises are 147.12, 17.96, 3.68 and 0.00 mm (S).

The files stay local, not in Git. Their checksums identify them:

| File | sha256 |
|---|---|
| `socketpress_scripted_seed6500.mp4` | `6732aecb909c10532fcb8ac3923cf08de21c327507ee260adf4f6f08787c6a1f` |
| `socketpress_scripted_seed6500_sheet.png` | `c101d55c32f2060e8559b17b98409162234396b6057d3c620f68e3796e356bf7` |
| `support_comparison_seed6500.mp4` | `eabcd6284eea578ef8f00d2b6ddf9a77aef89e62106ad9e0c8ce917d230a0c06` |
| `support_comparison_seed6500_sheet.png` | `51f1151ba13a41102e08e7a23ff57ad7fa32a00b37a1069041f7f8effc275b4d` |

Command, from the repository root, after the evaluation:

    PYTHONNOUSERSITE=1 PYTHONPATH=scripts python scripts/press_stage0c_video.py --seed 6500

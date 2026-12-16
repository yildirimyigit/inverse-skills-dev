# Audit video: no support, passive support and an active press (scripted)

`support_comparison_seed6300.mp4` (80 frames at 20 fps, three 640 × 480 panels side by side) shows
evaluation scene 6300 with Stage 0b's configuration (30 mm hover). All three panels start from the
same state, after the forward skill and grasp(peg,right), and run the same extract(peg,right).
Only the left hand differs:
- **A:** at rest;
- **B:** resting on the plate, with its set-point at the touch;
- **C:** set-point 8 mm below the plate.

Everything is scripted. The rises (147.35, 3.89 and 0.00 mm) match Stage 0b's records of the scene
(`../support_comparison_seed6300.json`). `support_comparison_seed6300_sheet.png` shows each panel at
the end of the lift.

The files stay local, not in Git. Their checksums identify them:

| File | sha256 |
|---|---|
| `support_comparison_seed6300.mp4` | `3108b72cf4c0d7fb7601cac879386e2106c44460e960d5f316fbf53f64b4a44a` |
| `support_comparison_seed6300_sheet.png` | `04a32a6b7d5bdf0ed256921cd04f49879f97e8e91094fcb0579943c20c9c9e40` |

Command, from the repository root:

    PYTHONNOUSERSITE=1 PYTHONPATH=scripts python artifacts/press_audit_20261216/support_comparison.py

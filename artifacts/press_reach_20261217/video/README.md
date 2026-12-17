# SocketPress with a reaching handoff: videos (local only; not in git)

Made by `scripts/press_reach_video.py` on evaluation scene 8100, the scene fixed in PROTOCOL.md §6 before
the evaluation ran. Everything filmed is SCRIPTED; no learned skill exists.

```
PYTHONNOUSERSITE=1 PYTHONPATH=scripts python scripts/press_reach_video.py --seed 8100
```

Its output is in `logs/video.log`, which stays local.

| File | SHA-256 | What |
|---|---|---|
| `scripted_forward_inverse_seed8100.mp4` | `49c9486e46a163e8996d103bce45ec95f924bcd844312003b6f42cbde029cfc4` | 16.8 s, 640×480, 20 fps. It starts from the reset, with the peg already in the right hand: the forward skill, then the inverse with the library and the scripted slide and 8 mm press in the hole (grasp → approach to the waiting pose → slide and press → extract → withdraw), then the forward skill again. |
| `scripted_forward_inverse_seed8100_sheet.png` | `4f92d6c1441651ef0ef5a8fa423835991f8ab4b4b31a5fbcf1d32cd367c4c912` | one still at the end of each step |
| `unsupported_comparison_seed8100.mp4` | `8065eda46aa6caeef7f3f8da64fe5764aef3534d97483728431097807ca84af2` | 5.0 s, 1280×960, 20 fps, a 2×2 grid from the handoff through `extract(peg,right)`. Each panel's lift is shown at half speed, and the lifts start together. |
| `unsupported_comparison_seed8100_sheet.png` | `f975390d921db1901ab6df8387ff8f38588a4fef00922f51a2b9506452b9182f` | each panel at its largest rise |

**The four panels:**
- **A, top left:** the left hand at rest. No support: the socket rises 147.09 mm.
- **B, top right:** the new handoff. The left hand stays at the waiting pose and no skill runs. The
  socket rises 147.10 mm, the same lift as A, with 0.0 N of left arm–socket contact and the arm 18–22 mm
  outside the plate's footprint throughout.
- **C, bottom left:** SocketPress's old handoff, 5 mm above the press point, with no skill. The rising
  plate meets the waiting hand: the rise is 17.99 mm, and `in_socket` and `in_region` end uncertain.
- **D, bottom right:** the scripted slide and 8 mm press from the waiting pose. The rise is 0.0 mm.

**Every frame shows:**
- SCRIPTED;
- which arm acts, and what the other arm does;
- the six predicate scores, in green once robustly true. `tcp_near` is the widened 20 cm one.
- the press force as `pressing` reads it;
- the contact force between the left arm and the socket at the end of the step;
- the socket's rise (and its largest so far), sideways shift and tilt;
- the left arm's clearance from the plate's footprint (bounding boxes; negative = over the plate).

**Checked against the evaluation's records of scene 8100:**
- video 1: restored, rise 0.0 mm, forward again; E's record says the same.
- video 2: the rises 147.09, 147.10 and 0.0 mm equal W's (147.09, 147.10) and E's (0.0). The old hover
  (17.99 mm) is not part of the evaluation; Stage 3–4's hover-only baseline rose 15.8–18.4 mm on its
  test scenes.

In D and in video 1, `pressing` drops during and after the lift: 0.09 at D's peak, 0.78 after `extract`
in video 1. The socket does not rise meanwhile. This is the dip in the force reading already reported
for SocketPress (Stage 0c and Stages 3–4).

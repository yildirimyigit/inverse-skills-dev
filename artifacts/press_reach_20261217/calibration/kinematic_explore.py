"""Scratch: a kinematic toy of uniform random exploration from a waiting pose DELTA mm before the press
point (y), 5 mm above the plate. Not physics: the hand follows its set-point within a step; in contact
the force is K * (surface - setpoint_z); the plate ends 100 mm before the press point, the table is 10 mm
lower. Success = the executive's stop: within 16.5 mm (robust zone) and every one of the last 3 steps
>= 19.5 N (robust force). Only ranks candidates."""
import numpy as np

K = 3.5  # N/mm, ~28 N at the 8 mm lead


def run(delta, step, lead_xy, lead_z, horizon, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    step = np.asarray(step, float)
    p = np.zeros((n, 3)); p[:, 1] = -delta; p[:, 2] = 5.0
    s = p.copy()
    forces = np.zeros((n, 3))
    done = np.zeros(n, bool); reach = np.zeros(n, bool); contact_zone = np.zeros(n, bool)
    for t in range(horizon):
        a = rng.uniform(-1, 1, (n, 3))
        s = s + a * step
        off = s - p
        nxy = np.linalg.norm(off[:, :2], axis=1)
        scale = np.minimum(1.0, lead_xy / np.maximum(nxy, 1e-9))
        off[:, :2] *= scale[:, None]
        off[:, 2] = np.clip(off[:, 2], -lead_z, lead_z)
        s = p + off
        surface = np.where(p[:, 1] >= -100.0, 0.0, -10.0)   # TCP z where the fingertips touch
        p = s.copy()
        f = K * np.clip(surface - s[:, 2], 0, None)
        p[:, 2] = np.maximum(s[:, 2], surface)
        forces = np.roll(forces, -1, axis=1); forces[:, -1] = np.where(p[:, 1] >= -100.0, f, 0.0)
        dist = np.linalg.norm(p[:, :2], axis=1)
        reach |= dist <= 20
        contact_zone |= (dist <= 20) & (forces[:, -1] > 0.5)
        done |= (dist <= 16.5) & (forces.min(axis=1) >= 19.5)
    return reach.mean(), contact_zone.mean(), done.mean()


print("delta  step(x,y,z)      lead_xy lead_z  H   reach  contact_in_zone  target")
for delta in (165,):
    for step, lxy, lz, H in [((5, 5, 25), 8, 8, 40), ((5, 5, 25), 8, 8, 100), ((10, 10, 25), 10, 8, 100),
                             ((15, 15, 25), 15, 8, 100), ((25, 25, 25), 25, 8, 100), ((25, 25, 25), 25, 8, 200),
                             ((40, 40, 25), 40, 8, 100), ((15, 15, 25), 15, 8, 200), ((25, 25, 10), 25, 8, 100),
                             ((25, 25, 10), 25, 8, 200)]:
        r, cz, d = run(delta, step, lxy, lz, H)
        print(f"{delta:4d}  {str(step):16s} {lxy:5d} {lz:6d} {H:4d}  {r:6.3f}  {cz:8.4f}        {d:7.4f}")

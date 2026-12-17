"""Scratch toy (as kinematic_explore.py) with each random action held for k control steps, and a PD lag:
the hand closes a fraction LAG of the gap to its set-point per step (the slide moved ~9 mm/step at 25 mm lead)."""
import numpy as np
K, LAG = 3.5, 0.4

def run(delta, step, lead_xy, lead_z, decisions, k, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    step = np.asarray(step, float)
    p = np.zeros((n, 3)); p[:, 1] = -delta; p[:, 2] = 5.0
    s = p.copy(); forces = np.zeros((n, 3))
    done = np.zeros(n, bool); reach = np.zeros(n, bool); cz = np.zeros(n, bool)
    for t in range(decisions * k):
        if t % k == 0:
            a = rng.uniform(-1, 1, (n, 3))
        s = s + a * step
        off = s - p
        nxy = np.linalg.norm(off[:, :2], axis=1)
        off[:, :2] *= np.minimum(1.0, lead_xy / np.maximum(nxy, 1e-9))[:, None]
        off[:, 2] = np.clip(off[:, 2], -lead_z, lead_z)
        s = p + off
        surface = np.where(p[:, 1] >= -100.0, 0.0, -10.0)
        p = p + LAG * (s - p)
        f = K * np.clip(surface - s[:, 2], 0, None)
        p[:, 2] = np.maximum(p[:, 2], surface)
        forces = np.roll(forces, -1, axis=1); forces[:, -1] = np.where(p[:, 1] >= -100.0, f, 0.0)
        dist = np.linalg.norm(p[:, :2], axis=1)
        reach |= dist <= 20; cz |= (dist <= 20) & (forces[:, -1] > 0.5)
        done |= (dist <= 16.5) & (forces.min(axis=1) >= 19.5)
    return reach.mean(), cz.mean(), done.mean()

print("step(x,y,z)        lead   k  decisions ctrl_steps  reach  contact_zone  target")
for step, lxy, k, D in [((25, 25, 10), 25, 1, 100), ((25, 25, 10), 25, 1, 200), ((25, 25, 10), 25, 3, 40), ((25, 25, 10), 25, 5, 20),
                        ((25, 25, 10), 25, 5, 40), ((25, 25, 10), 25, 8, 25), ((25, 25, 10), 25, 10, 20), ((15, 15, 10), 15, 5, 40),
                        ((40, 40, 10), 40, 5, 40), ((10, 10, 10), 10, 10, 30)]:
    r, c, d = run(165, step, lxy, 8, D, k)
    print(f"{str(step):16s} {lxy:4d} {k:3d} {D:6d} {D*k:9d}   {r:6.3f}  {c:8.4f}   {d:8.4f}")

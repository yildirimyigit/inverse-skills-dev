"""Scratch: where does the socket move during the scripted slide and press? Debugging scene 8000."""
import numpy as np
import press_stage0b_common as c
import press_reach_feasibility as ev
from inverse_skills.envs import press_primitives as prim
from inverse_skills.envs import press_reach as pr
from inverse_skills.envs import press_hole_env as phe
import press_reach_video as vid

env = phe.make_scene()
obs = pr.approach(env, prim.grasp(env, prim.forward(env, prim.reset(env, 8000))))
print("at waiting: shift", c.shift_mm(obs), "tcp-press", np.round((prim.tcp(obs, "left") - prim.press_point(obs)) * 1000, 1))
rows = []
orig = prim.step
def step(env_, obs_, moving=None):
    o = orig(env_, obs_, moving)
    off = (prim.tcp(o, "left") - prim.press_point(o)) * 1000
    rows.append((round(off[1], 1), round(off[2], 1), c.shift_mm(o), round(vid.left_on_socket_n(env_), 1), round(float(prim.press_history(o)[-1]), 1)))
    return o
prim.step = step
obs = prim.move(env, obs, "left", prim.hover_point(obs), steps=100, tol=0.003, scale=pr.SLIDE_SCALE)
n_slide = len(rows)
obs, touched = prim.press(env, obs, 0.008)
prim.step = orig
for i, r in enumerate(rows):
    print("slide" if i < n_slide else "press", i, "tcp y/z rel press point", r[0], r[1], "shift", r[2], "left-socket N", r[3], "press N", r[4])
env.close()

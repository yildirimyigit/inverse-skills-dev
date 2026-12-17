"""Scratch: the left hand's collision extents (world) at the 5 mm hover, relative to the TCP."""
import numpy as np
from mani_skill.utils.geometry.trimesh_utils import get_component_mesh
import press_stage0_common as c0
from inverse_skills.envs import press_primitives as prim
from inverse_skills.envs import press_env as geo

env = c0.make()
obs = prim.approach(env, prim.grasp(env, prim.forward(env, prim.reset(env, 6000))))
u = env.unwrapped
tcp = prim.tcp(obs, "left")
print("left tcp", np.round(tcp, 4), "press point", np.round(prim.press_point(obs), 4), "socket", np.round(prim.socket_pos(obs), 4))
for link in u.left_agent.robot.links:
    comp = link._objs[0]
    mesh = get_component_mesh(comp, to_world_frame=True)
    if mesh is None:
        continue
    lo, hi = mesh.bounds
    print(f"{link.name:28s} x[{(lo[0]-tcp[0])*1000:7.1f},{(hi[0]-tcp[0])*1000:7.1f}] y[{(lo[1]-tcp[1])*1000:7.1f},{(hi[1]-tcp[1])*1000:7.1f}] z[{(lo[2]-tcp[2])*1000:7.1f},{(hi[2]-tcp[2])*1000:7.1f}]  (mm from TCP)")
env.close()

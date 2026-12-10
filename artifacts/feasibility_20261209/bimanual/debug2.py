"""Debug: hand sizes and left-right contacts in the secured trial. Prints only."""
import sys
sys.path.insert(0, ".")
import gymnasium as gym
import numpy as np
import spike as sp
import spike_env as se

env = gym.make("SocketSpike-v1", obs_mode="state_dict", control_mode="pd_ee_delta_pos", sim_backend="cpu")
env.reset(seed=0, options={"socket_xy": (0.0, 0.0), "peg_inserted": True})
u = env.unwrapped
arms = sp.Arms(env); arms.run(10)
for arm in ("left", "right"):
    for link in arms.agents[arm].robot.links:
        if link.name in ("panda_hand", "panda_leftfinger", "panda_rightfinger"):
            lo, hi = None, None
            for body in link._bodies:
                for s in body.entity.find_component_by_type(__import__("sapien").physx.PhysxRigidDynamicComponent).collision_shapes if False else []:
                    pass
            print(arm, link.name, "pose", link.pose.p[0].numpy().round(3))
left_links = set(l.name for l in arms.agents["left"].robot.links)


def lr_contacts():
    found = []
    for c in u.scene.px.get_contacts():
        a, b = c.bodies[0].entity.name, c.bodies[1].entity.name
        if (("panda-0" in a or "scene-0-panda-0" in a) and "panda-1" in b) or ("panda-1" in a and "panda-0" in b):
            found.append((a, b))
    return found

sock0 = arms.socket_pos(); tab = sock0 + np.array(se.TAB_CENTER)
arms.move("left", [tab[0], tab[1], 0.20], 80)
arms.move("left", [tab[0], tab[1], tab[2]], 80, scale=0.5, tol=0.003)
arms.gripper("left", -1.0)
peg = arms.peg_pos(); gz = peg[2] + se.PEG_HALF[2] - 0.02
arms.move("right", [peg[0], peg[1], 0.25], 80)
for i in range(16):
    arms.move("right", [peg[0], peg[1], gz], 5, scale=0.5, tol=0.003)
    c = lr_contacts()
    print(f"right tcp z {arms.tcp('right')[2]:.3f}  socket {(arms.socket_pos()-sock0).round(4)}  left-right contacts {sorted(set(c))[:3]}")
names = sorted({c.bodies[0].entity.name for c in u.scene.px.get_contacts()} | {c.bodies[1].entity.name for c in u.scene.px.get_contacts()})
print("entity names in contact:", names[:30])

"""Scratch: the Panda hand's collision extent in the TCP frame, and top-down IK for the left arm."""
import numpy as np, gymnasium as gym, torch, sapien
import inverse_skills.envs  # noqa
from inverse_skills.envs import socket_primitives as prim
from mani_skill.utils.geometry.trimesh_utils import get_component_meshes
torch.set_num_threads(1)
env = gym.make("SocketPeg-v1", obs_mode="state_dict", control_mode="pd_ee_delta_pos", sim_backend="cpu")
obs = prim.reset(env, 0)
u = env.unwrapped
for arm, agent in (("left", u.left_agent), ("right", u.right_agent)):
    tcp = agent.tcp.pose
    T = tcp.to_transformation_matrix()[0].cpu().numpy()
    Tinv = np.linalg.inv(T)
    print(arm, "tcp", np.round(tcp.p[0].cpu().numpy(), 3), "tcp z-axis (world)", np.round(T[:3, 2], 3), "closing axis y", np.round(T[:3, 1], 3))
    for name in ("panda_hand", "panda_leftfinger", "panda_rightfinger", "panda_link7", "panda_link6"):
        link = agent.robot.links_map[name]
        pts = []
        for m in get_component_meshes(link._objs[0]):
            v = np.c_[m.vertices, np.ones(len(m.vertices))]
            Tl = link.pose.to_transformation_matrix()[0].cpu().numpy()
            pts.append((Tinv @ Tl @ v.T).T[:, :3])
        if pts:
            p = np.vstack(pts)
            print(f"   {name:18s} in TCP frame: min {np.round(p.min(0), 3)} max {np.round(p.max(0), 3)}")
    print("   qpos", np.round(agent.robot.get_qpos()[0].cpu().numpy(), 3))
env.close()

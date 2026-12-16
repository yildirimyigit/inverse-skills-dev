"""Scratch (calibration scenes): does a held press creep the socket sideways, and with what force direction?"""
import numpy as np, gymnasium as gym, torch
from mani_skill.utils import sapien_utils
import inverse_skills.envs  # noqa
from inverse_skills.envs import press_primitives as pp
torch.set_num_threads(1)
env = gym.make("SocketPress-v1", obs_mode="state_dict", control_mode="pd_ee_delta_pos", sim_backend="cpu")
u = env.unwrapped
def force_vec():
    contacts = u.scene.px.get_contacts(); sock = u.socket_body._bodies[0].entity; tot = np.zeros(3)
    for l in u._left_links():
        tot += sapien_utils.compute_total_impulse(sapien_utils.get_pairwise_contacts(contacts, l._bodies[0].entity, sock))
    return -tot / u.scene.px.timestep          # force ON the socket
for seed in (6000, 6005):
    for depth in (0.004, 0.012):
        obs = pp.reset(env, seed); obs = pp.forward(env, obs); obs = pp.grasp(env, obs); obs = pp.approach(env, obs)
        obs, _ = pp.press(env, obs, depth, settle=0)
        y0 = pp.socket_pos(obs)[1]; t0 = pp.tcp(obs, "left")
        line = []
        for i in range(100):
            obs = pp.step(env, obs)
            if i in (0, 9, 24, 49, 99):
                f = force_vec()
                line.append(f"t{i+1}: dy {1000*(pp.socket_pos(obs)[1]-y0):5.1f} hand dy {1000*(pp.tcp(obs,'left')[1]-t0[1]):5.1f} F {np.round(f,1)}")
        print(seed, depth*1000, "mm |", " | ".join(line))
        q = u.left_agent.robot.get_qpos()[0].numpy()[:7]
        print("   left q", np.round(q, 2), "tcp z-axis", np.round(u.left_agent.tcp.pose.to_transformation_matrix()[0].numpy()[:3,2], 3))
env.close()

"""Probe: how hard do the pads press on the inserted peg? Prints only."""
import sys
sys.path.insert(0, ".")
import gymnasium as gym
import numpy as np
import spike_env  # noqa: F401


def probe(params, label):
    env = gym.make("SocketSpike-v1", obs_mode="state_dict", control_mode="pd_ee_delta_pos",
                   sim_backend="cpu", params=params)
    env.reset(seed=0, options={"peg_inserted": True})
    u = env.unwrapped
    zero = {k: np.zeros(4, dtype=np.float32) for k in env.action_space.keys()}
    for _ in range(40):
        env.step(zero)
    pads = [l for l in u.socket.links if l.name.startswith("pad")]
    f = [u.scene.get_pairwise_contact_forces(u.peg, p)[0].numpy() for p in pads]
    print(f"{label:30s} qpos {u.socket.get_qpos().numpy().round(4)}  pad->peg force x "
          f"{[round(float(v[0]), 2) for v in f]}  expected |N| {params.get('pad_k', 5000) * params.get('preload', 0.002):.1f}")
    env.close()


if __name__ == "__main__":
    probe({}, "default")
    probe({"solver_iters": 50}, "solver 50")
    probe({"sim_freq": 500}, "sim 500 Hz")
    probe({"sim_freq": 500, "solver_iters": 50}, "sim 500 Hz + solver 50")

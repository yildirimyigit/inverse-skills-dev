"""Scratch probe 1: a waiting pose beyond the plate's near end. Not a result."""
import sys, json
import numpy as np
from mani_skill.utils.geometry.trimesh_utils import get_component_mesh
import press_stage0_common as c0
import press_stage0b_common as c
from inverse_skills.envs import press_primitives as prim
from inverse_skills.envs import press_env as geo

D_REF = 0.008
DELTA = float(sys.argv[2]) if len(sys.argv) > 2 else 0.165


def staging(obs):
    return prim.press_point(obs) + np.array([0.0, -DELTA, prim.HOVER])


def aabbs(env, links):
    out = {}
    for link in links:
        m = get_component_mesh(link._objs[0], to_world_frame=True)
        if m is not None:
            out[link.name] = m.bounds
    return out


def footprint_gap(env):
    """Smallest horizontal gap (mm) between any left-arm link's AABB and the plate's AABB, with the
    link's lowest point; negative = overlapping in projection."""
    u = env.unwrapped
    plate = aabbs(env, [u.socket_body])["socket_body"]
    rows = []
    for name, (lo, hi) in aabbs(env, u.left_agent.robot.links).items():
        dx = max(plate[0][0] - hi[0], lo[0] - plate[1][0])
        dy = max(plate[0][1] - hi[1], lo[1] - plate[1][1])
        gap = np.hypot(max(dx, 0), max(dy, 0)) if (dx > 0 or dy > 0) else max(dx, dy)
        rows.append((gap * 1000, name, lo[2] * 1000))
    return min(rows)


class SubstepContacts:
    """Total contact impulse between any left-arm link and any socket link, per substep."""
    def __init__(self, env):
        self.u = env.unwrapped
        self.left = {l._bodies[0].entity for l in self.u.left_agent.robot.links}
        self.sock = {l._bodies[0].entity for l in self.u.socket.links}
        self.total = 0.0
        self.max_force = 0.0
        orig = self.u._after_simulation_step
        def hook():
            orig()
            f = 0.0
            for ct in self.u.scene.px.get_contacts():
                a, b = ct.bodies[0].entity, ct.bodies[1].entity
                if (a in self.left and b in self.sock) or (b in self.left and a in self.sock):
                    f += float(np.linalg.norm(sum((p.impulse for p in ct.points), np.zeros(3))))
            self.total += f
            self.max_force = max(self.max_force, f / self.u.scene.px.timestep)
        self.u._after_simulation_step = hook


def lift(env, obs):
    with c0.watching(env, with_scores=True) as log:
        obs = prim.extract(env, obs)
    s = c.scores(obs)
    return obs, {k: v for k, v in c.lift_summary(log, s).items() if k != "scores"}, s


seed = int(sys.argv[1])
env = c0.make()
out = {"seed": seed, "delta": DELTA}

# A: left hand at rest, unsupported
obs = prim.grasp(env, prim.forward(env, prim.reset(env, seed)))
w = SubstepContacts(env)
obs, out["rest"], _ = lift(env, obs)
out["rest"]["left_socket_impulse"] = w.total

# B: left hand at the waiting pose, unsupported
obs = prim.grasp(env, prim.forward(env, prim.reset(env, seed)))
obs = prim.move(env, obs, "left", staging(obs), steps=100, tol=0.003)
s = c.scores(obs)
gap = footprint_gap(env)
out["staging"] = {"tcp_minus_press_mm": [round(v * 1000, 1) for v in prim.tcp(obs, "left") - prim.press_point(obs)],
                  "dist_mm": round(float(np.linalg.norm(prim.tcp(obs, "left") - prim.press_point(obs))) * 1000, 1),
                  "footprint_gap_mm": round(gap[0], 1), "nearest_link": gap[1], "its_bottom_z_mm": round(gap[2], 1),
                  "scores": {k: round(v, 3) for k, v in s.items()}}
w = SubstepContacts(env)
obs, out["staged_unsupported"], s_after = lift(env, obs)
out["staged_unsupported"]["left_socket_impulse"] = w.total
out["staged_unsupported"]["left_socket_max_force"] = w.max_force
out["staged_unsupported"]["final_shift_mm"] = c.shift_mm(obs)

# C: scripted: slide to the hover point, press D_ref, extract, withdraw
obs = prim.grasp(env, prim.forward(env, prim.reset(env, seed)))
obs = prim.move(env, obs, "left", staging(obs), steps=100, tol=0.003)
with c0.watching(env) as slide_log:
    obs = prim.move(env, obs, "left", prim.hover_point(obs), steps=100, tol=0.003, scale=0.25)
out["slide"] = {"steps": len(slide_log), "max_shift_mm": max(max(abs(v) for v in r["shift"]) for r in slide_log),
                "max_step_force": max(r["step_mean"] for r in slide_log),
                "gap_mm_after": round(float((prim.tcp(obs, "left") - prim.press_point(obs))[2]) * 1000, 2)}
obs, touched = prim.press(env, obs, D_REF)
out["press"] = {"touched": touched, "forces": c.handoff_forces(obs), "pressing": round(c.scores(obs)["pressing(socket,left)"], 3)}
obs, out["scripted_lift"], _ = lift(env, obs)
obs = prim.withdraw(env, obs)
out["scripted_final"] = c.robust(c.scores(obs))
env.close()
print("RESULT " + json.dumps(out))

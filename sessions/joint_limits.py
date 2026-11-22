"""
Lecture 4, demo 5 - Inequality task: a joint limit above the end effector (slides 19, 21, 45-46).
================================================================================================

A 3-link planar arm reaches a target with its end effector (equality task,
m = 2), under the inequality q_2 <= q_M on the elbow, which has the highest
priority (slide 21). The joint-limit task has the reference rate
k_jl (x* - q_2) toward x* = q_M - beta, inside the region where the inequality
holds (the same x* for every controller), and is weighted by its activation
alpha (slide 45). Four controllers:

    none          no joint-limit task: q_dot = J^# K x~
    switch        alpha = 1 when q_2 > q_M, else 0 (no buffer)
    smooth        alpha rises smoothly across the buffer, plain weighted pseudo-inverse
    regularized   the same alpha, with the regularized pseudo-inverse of Simetti and
                  Casalino (course/activation.py: icat), the last level minimizing q_dot

Levels are solved in priority order, each in the null space left by the levels
above (prioritized least squares). The control runs at dt = 0.02 s, and a
joint velocity above 2 rad/s is scaled down (all joints together), as a real
drive would saturate.
"""
from __future__ import annotations

import numpy as np

from course.activation import activation_upper, icat, prioritized_weighted
from course.redundancy import chain_points, link_jacobian, link_position, pinv

from .common import Session

LENGTHS = np.array([1.0, 0.8, 0.6])
Q0 = np.array([0.3, 1.2, 0.9])
Q_MAX = 1.6                     # elbow limit (rad)
DT, T_END = 0.02, 8.0
K_EE, K_JL = 2.0, 2.0
MAX_SPEED = 2.0                 # rad/s
REACH = 0.97
MODES = ("none", "switch", "smooth", "regularized")
DRAW_EVERY = 2
J_LIMIT = np.array([[0.0, 1.0, 0.0]])


def plain(J):
    return pinv(J)


class JointLimitSession(Session):

    def __init__(self, preset: str = "redundancy"):
        self.mode, self.beta = "regularized", 0.3
        self.act_preset(preset if preset in PRESETS else "redundancy")

    def act_reset(self):
        self.mode, self.beta = "regularized", 0.3
        return self.act_preset("redundancy")

    def act_preset(self, name: str):
        self.preset = name
        self.target = np.array(PRESETS[name], float)
        self._run()
        return self.state()

    def act_set(self, mode=None, beta=None, target=None):
        if mode is not None:
            if mode not in MODES:
                raise KeyError(f"unknown mode: {mode}")
            self.mode = mode
        if beta is not None:
            self.beta = float(np.clip(beta, 0.05, 0.8))
        if target is not None:
            t = np.asarray(target, float)
            r = np.linalg.norm(t)
            limit = REACH * LENGTHS.sum()
            self.target = t * (limit / r) if r > limit else t
            self.preset = None
        self._run()
        return self.state()

    # ------------------------------------------------------------------ simulation
    def activation(self, q2, mode):
        return float(activation_upper(q2, Q_MAX, 0.0 if mode == "switch" else self.beta))

    def _simulate(self, mode):
        q = Q0.copy()
        Q, A, E, V = [q.copy()], [], [], []
        x_star = Q_MAX - self.beta
        for _ in range(int(round(T_END / DT))):
            J = link_jacobian(q, LENGTHS)
            err = self.target - link_position(q, LENGTHS)
            v_ee = K_EE * err
            alpha = 0.0 if mode == "none" else self.activation(q[1], mode)
            v_jl = np.array([K_JL * (x_star - q[1])])
            if mode == "none":
                qd = pinv(J) @ v_ee
            elif mode == "regularized":
                qd = icat([(J_LIMIT, np.diag([alpha]), v_jl), (J, np.eye(2), v_ee)], 3)
            else:
                qd = prioritized_weighted([(J_LIMIT, np.diag([alpha]), v_jl), (J, np.eye(2), v_ee)], 3, plain)
            peak = np.abs(qd).max()
            if peak > MAX_SPEED:
                qd = qd * (MAX_SPEED / peak)
            A.append(alpha); E.append(np.linalg.norm(err)); V.append(qd)
            q = q + DT * qd
            Q.append(q.copy())
        E.append(np.linalg.norm(self.target - link_position(q, LENGTHS)))
        A.append(0.0 if mode == "none" else self.activation(q[1], mode))
        V = np.array(V)
        late = V[-int(3.0 / DT):]
        moving = np.linalg.norm(late, axis=1) > 1e-3
        reversals = np.sum(late[1:] * late[:-1], axis=1) < 0              # the joint velocity turns back
        return {"q": np.array(Q), "alpha": np.array(A), "e_norm": np.array(E), "qdot": V,
                "max_q2": float(np.max(np.array(Q)[:, 1])), "final_error": float(E[-1]),
                "max_jump": float(np.abs(np.diff(V, axis=0)).max()),
                "flips": int(np.sum(reversals & moving[1:] & moving[:-1])),
                "time_over": float(np.sum(np.array(Q)[:, 1] > Q_MAX + 1e-6) * DT),
                "saturated": float(np.sum(np.abs(V).max(axis=1) >= MAX_SPEED - 1e-9) * DT)}

    def _run(self):
        self.run = self._simulate(self.mode)
        self.free = self.run if self.mode == "none" else self._simulate("none")

    # ------------------------------------------------------------------ state
    def state(self) -> dict:
        r, f = self.run, self.free
        n = len(r["q"])
        frames = list(range(0, n, DRAW_EVERY)) + ([n - 1] if (n - 1) % DRAW_EVERY else [])
        return {
            "preset": self.preset, "mode": self.mode, "beta": self.beta, "target": self.target,
            "q_max": Q_MAX, "x_star": Q_MAX - self.beta,
            "lengths": LENGTHS, "dt": DT, "max_speed": MAX_SPEED, "reach": float(LENGTHS.sum()),
            "times": np.arange(n) * DT, "frames": frames,
            "points": [chain_points(r["q"][i], LENGTHS) for i in frames],
            "points_free": [chain_points(f["q"][i], LENGTHS) for i in frames],
            "ee_path": np.array([link_position(r["q"][i], LENGTHS) for i in frames]),
            "q": r["q"], "q2_free": f["q"][:, 1], "alpha": r["alpha"], "e_norm": r["e_norm"],
            "qdot": np.vstack([r["qdot"], r["qdot"][-1:]]),
            "max_q2": r["max_q2"], "max_q2_free": f["max_q2"], "final_error": r["final_error"],
            "final_error_free": f["final_error"], "max_jump": r["max_jump"], "flips": r["flips"],
            "time_over": r["time_over"], "saturated": r["saturated"],
        }


PRESETS = {
    "redundancy": [-0.3, 0.7],        # reachable with q_2 <= q_M, but the minimum-norm motion folds past it
    "sacrifice": [0.4, 0.5],          # too close to the base: not reachable with q_2 <= q_M
    "free": [1.6, 0.6],               # far from the limit: the joint-limit task stays inactive
}

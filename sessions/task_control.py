"""
Lecture 4, demo 2 - Task control and a secondary task in the null space (slides 16, 24-25).
===========================================================================================

The 3-link arm of slide 3 controls the end-effector position x (m = 2) with

    q_dot = J^# (x_dot_d + K x~) + N q_dot_0,       x~ = x_d - x,  K = k I,

integrated with a step dt (Euler). The reference is a fixed point (regulation,
x_dot_d = 0) or a point running on a circle. The secondary objective is to
stay close to a rest posture q_r: q_dot_0 = -k_0 (q - q_r), the gradient of
H = |q - q_r|^2 / 2. Every run is computed twice, with and without q_dot_0, to
check the invariance property of slide 16: the task error is the same.
"""
from __future__ import annotations

import numpy as np

from course.redundancy import chain_points, link_jacobian, link_position, null_projector, pinv

from .common import Session

LENGTHS = np.ones(3)
Q_START = np.radians([51.82, 7.08, -98.94])        # configuration A of slide 3, end effector at (1.9, 1.0)
Q_REST = np.radians([100.0, -60.0, -60.0])         # rest posture of the secondary objective
DT = 0.02
RADIUS, OMEGA = 0.5, 1.0                           # circle of the tracking reference (rad/s)
REACH = 0.97
REFERENCES = ("point", "circle")
DRAW_EVERY = 2


class TaskControlSession(Session):

    def __init__(self, preset: str = "point"):
        self.act_preset(preset if preset in PRESETS else "point")

    def act_reset(self):
        return self.act_preset("point")

    def act_preset(self, name: str):
        spec = PRESETS[name]
        self.preset = name
        self.reference, self.k, self.k0 = spec["reference"], spec["k"], spec["k0"]
        self.feedforward = spec["feedforward"]
        self.target = np.array(spec.get("target", [0.6, 1.7]), float)
        self._run()
        return self.state()

    def act_set(self, reference=None, k=None, k0=None, feedforward=None, target=None):
        if reference is not None:
            if reference not in REFERENCES:
                raise KeyError(f"unknown reference: {reference}")
            self.reference = reference
        if k is not None:
            self.k = float(np.clip(k, 0.0, 10.0))
        if k0 is not None:
            self.k0 = float(np.clip(k0, 0.0, 5.0))
        if feedforward is not None:
            self.feedforward = bool(feedforward)
        if target is not None:
            t = np.asarray(target, float)
            r = np.linalg.norm(t)
            limit = REACH * LENGTHS.sum() - (RADIUS if self.reference == "circle" else 0.0)
            self.target = t * (limit / r) if r > limit else t
        self.preset = None
        self._run()
        return self.state()

    # ------------------------------------------------------------------ simulation
    @property
    def duration(self):
        return 2 * 2 * np.pi / OMEGA if self.reference == "circle" else 6.0

    def desired(self, t):
        """x_d(t) and x_dot_d(t). The circle starts at the end effector, centred on the target's side."""
        if self.reference == "point":
            return self.target.copy(), np.zeros(2)
        x0 = link_position(Q_START, LENGTHS)
        centre = x0 + RADIUS * (self.target - x0) / max(np.linalg.norm(self.target - x0), 1e-9)
        a0 = np.arctan2(*(x0 - centre)[::-1])
        a = a0 + OMEGA * t
        return centre + RADIUS * np.array([np.cos(a), np.sin(a)]), RADIUS * OMEGA * np.array([-np.sin(a), np.cos(a)])

    def _simulate(self, k0):
        steps = int(round(self.duration / DT))
        q = Q_START.copy()
        Q, X, XD, E, H, V = [], [], [], [], [], []
        for i in range(steps + 1):
            t = i * DT
            xd, xd_dot = self.desired(t)
            x = link_position(q, LENGTHS)
            err = xd - x
            Q.append(q.copy()); X.append(x); XD.append(xd); E.append(np.linalg.norm(err))
            H.append(0.5 * float(np.sum((q - Q_REST) ** 2)))
            if i == steps:
                break
            J = link_jacobian(q, LENGTHS)
            Jp = pinv(J, eps=0.05, damping=0.05)
            qd = Jp @ ((xd_dot if self.feedforward else 0.0) + self.k * err)
            qd = qd + null_projector(J, Jp) @ (-k0 * (q - Q_REST))
            V.append(qd)
            q = q + DT * qd
        return {"q": np.array(Q), "x": np.array(X), "x_d": np.array(XD), "e_norm": np.array(E),
                "H": np.array(H), "qdot": np.array(V)}

    def _run(self):
        self.with_secondary = self._simulate(self.k0)
        self.without = self._simulate(0.0)

    # ------------------------------------------------------------------ state
    def state(self) -> dict:
        a, b = self.with_secondary, self.without
        n = len(a["q"])
        times = np.arange(n) * DT
        frames = list(range(0, n, DRAW_EVERY)) + ([n - 1] if (n - 1) % DRAW_EVERY else [])
        e0 = a["e_norm"][0]
        return {
            "preset": self.preset, "reference": self.reference, "k": self.k, "k0": self.k0,
            "feedforward": self.feedforward, "target": self.target, "dt": DT,
            "lengths": LENGTHS, "q_rest": Q_REST, "rest_points": chain_points(Q_REST, LENGTHS),
            "times": times, "frames": frames,
            "points": [chain_points(a["q"][i], LENGTHS) for i in frames],
            "points_without": [chain_points(b["q"][i], LENGTHS) for i in frames],
            "x": a["x"], "x_d": a["x_d"], "x_without": b["x"],
            "e_norm": a["e_norm"], "e_norm_without": b["e_norm"],
            "e_model": e0 * np.exp(-self.k * times) if self.reference == "point" else None,
            "H": a["H"], "H_without": b["H"],
            "q": a["q"], "q_without": b["q"],
            "qdot_norm": np.r_[np.linalg.norm(a["qdot"], axis=1), np.linalg.norm(a["qdot"][-1])],
            "invariance_gap": float(np.abs(a["e_norm"] - b["e_norm"]).max()),
            "x_gap": float(np.linalg.norm(a["x"] - b["x"], axis=1).max()),
            "q_gap": float(np.linalg.norm(a["q"][-1] - b["q"][-1])),
            "final_error": float(a["e_norm"][-1]), "max_error_late": float(a["e_norm"][n // 2:].max()),
            "time_5pct": float(np.log(20) / self.k) if self.k > 0 else None,
        }


PRESETS = {
    "point": {"reference": "point", "k": 2.0, "k0": 0.0, "feedforward": True, "target": [0.6, 1.7]},
    "secondary": {"reference": "point", "k": 2.0, "k0": 1.5, "feedforward": True, "target": [0.6, 1.7]},
    "circle": {"reference": "circle", "k": 5.0, "k0": 1.0, "feedforward": True, "target": [0.9, 0.6]},
    "no-feedback": {"reference": "circle", "k": 0.0, "k0": 0.0, "feedforward": True, "target": [0.9, 0.6]},
}

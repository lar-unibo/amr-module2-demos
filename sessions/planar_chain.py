"""
Lecture 4, demo 4 - Example: n-link planar manipulator (slides 39-43).
=======================================================================

A planar chain of n equal links (total length L) with three tasks in priority:
a = end-effector position (2), b = end-effector orientation x_b = sum q_i (1),
c = position of the end of link m (2). Both methods run from the same start,
with q_dot = sum_i P_i J_i^# K_i x~_i (x_dot_d = 0) and the projectors N_a N_b
(successive) or N_ab (augmented) in front of task c.

The independency test of slide 43 is computed at the start configuration:
rho(J_c^T) + rho([J_a^T J_b^T]) = rho([J_a^T J_b^T J_c^T]). It holds for
m <= n - 3: with m = n - 2 a single link joins point c to the last link, and its
fixed length ties the five task variables together (rank 4).

The pseudo-inverses are damped below a singular value of 0.02 (exact above),
so that a target out of reach drives the chain to a stretched configuration
without unbounded joint velocities. Targets are kept inside the reach of the
links that move them.
"""
from __future__ import annotations

import numpy as np

from course.redundancy import (chain_points, link_jacobian, link_position, orientation, orientation_jacobian,
                               pinv, priority_velocity, rank, relationship, wrap)

from .common import Session

TOTAL = 2.4                       # total length of the chain
DT, T_END = 0.03, 15.0
EPS, DAMPING = 0.02, 0.05         # damped pseudo-inverse near singular values (see the docstring)
REACH = 0.97
DRAW_EVERY = 2
METHODS = ("successive", "augmented")


def inverse(J):
    return pinv(J, eps=EPS, damping=DAMPING)


def start_configuration(n):
    """A gentle curl, the same shape for every n."""
    return np.full(n, 1.6 / n) + 0.25 * np.sin(np.arange(n) + 1.0) * 6.0 / n


def home_configuration(n):
    """The configuration that defines the default (compatible) targets."""
    return np.full(n, 2.4 / n) - 0.35 * np.cos(1.3 * np.arange(n)) * 6.0 / n


class PlanarChainSession(Session):

    def __init__(self, preset: str = "compatible"):
        self.gains = [4.0, 4.0, 4.0]
        self.act_preset(preset if preset in PRESETS else "compatible")

    def act_reset(self):
        self.gains = [4.0, 4.0, 4.0]
        return self.act_preset("compatible")

    def act_preset(self, name: str):
        spec = PRESETS[name]
        self.preset, self.n, self.m = name, spec["n"], spec["m"]
        self._default_targets()
        dx = np.asarray(spec.get("c_shift", [0.0, 0.0]), float) * TOTAL / 2.4
        self.x_c = self._clamp(self.x_c + dx, self.m)
        self._run()
        return self.state()

    def act_set(self, n=None, m=None, ka=None, kb=None, kc=None, x_a=None, x_b=None, x_c=None):
        if n is not None and int(n) != self.n:
            self.n = int(np.clip(n, 4, 12))
            self.m = int(np.clip(self.m, 2, self.n - 1))
            self._default_targets()
        if m is not None and int(m) != self.m:
            self.m = int(np.clip(m, 2, self.n - 1))
            self.x_c = link_position(home_configuration(self.n), self.lengths, self.m)
        for i, k in enumerate((ka, kb, kc)):
            if k is not None:
                self.gains[i] = float(np.clip(k, 0.2, 10.0))
        if x_a is not None:
            self.x_a = self._clamp(x_a, self.n)
        if x_b is not None:
            self.x_b = float(x_b)
        if x_c is not None:
            self.x_c = self._clamp(x_c, self.m)
        self.preset = None
        self._run()
        return self.state()

    # ------------------------------------------------------------------ helpers
    @property
    def lengths(self):
        return np.full(self.n, TOTAL / self.n)

    def _clamp(self, p, links):
        p = np.asarray(p, float)
        limit = REACH * links * TOTAL / self.n
        r = np.linalg.norm(p)
        return p * (limit / r) if r > limit else p

    def _default_targets(self):
        q = home_configuration(self.n)
        L = self.lengths
        self.x_a, self.x_b, self.x_c = link_position(q, L), orientation(q), link_position(q, L, self.m)

    def _tasks(self, q):
        L, n, m = self.lengths, self.n, self.m
        Js = [link_jacobian(q, L), orientation_jacobian(n), link_jacobian(q, L, m)]
        pts = chain_points(q, L)
        errs = [self.x_a - pts[n], np.array([wrap(self.x_b - orientation(q))]), self.x_c - pts[m]]
        return Js, [k * e for k, e in zip(self.gains, errs)], errs

    def _simulate(self, method):
        q = start_configuration(self.n)
        Q, E = [q.copy()], []
        for _ in range(int(round(T_END / DT))):
            Js, refs, errs = self._tasks(q)
            E.append([np.linalg.norm(errs[0]), abs(errs[1][0]), np.linalg.norm(errs[2])])
            q = q + DT * priority_velocity(Js, refs, method, inverse)
            Q.append(q.copy())
        _, _, errs = self._tasks(q)
        E.append([np.linalg.norm(errs[0]), abs(errs[1][0]), np.linalg.norm(errs[2])])
        return np.array(Q), np.array(E)

    def _run(self):
        self.runs = {method: self._simulate(method) for method in METHODS}

    # ------------------------------------------------------------------ state
    def state(self) -> dict:
        L, n, m = self.lengths, self.n, self.m
        q0 = start_configuration(n)
        Js, _, _ = self._tasks(q0)
        Jab = np.vstack(Js[:2])
        ranks = {"c": rank(Js[2].T, 1e-6), "ab": rank(Jab.T, 1e-6), "abc": rank(np.vstack(Js).T, 1e-6)}
        pairs = {key: relationship(A, B)["kind"] for key, (A, B) in
                 {"ab": (Js[0], Js[1]), "ac": (Js[0], Js[2]), "bc": (Js[1], Js[2]), "c_ab": (Jab, Js[2])}.items()}
        runs = {}
        for method, (Q, E) in self.runs.items():
            frames = list(range(0, len(Q), DRAW_EVERY)) + ([len(Q) - 1] if (len(Q) - 1) % DRAW_EVERY else [])
            points = np.array([chain_points(Q[i], L) for i in frames])
            runs[method] = {
                "points": points, "errors": E,
                "final": E[-1], "ee_path": points[:, n], "c_path": points[:, m],
                "phi": np.array([orientation(Q[i]) for i in frames]),
                "max_speed": float(np.abs(np.diff(Q, axis=0)).max() / DT),
            }
        return {
            "preset": self.preset, "n": n, "m": m, "gains": self.gains, "lengths": L, "total": TOTAL,
            "x_a": self.x_a, "x_b": self.x_b, "x_c": self.x_c,
            "reach_a": REACH * TOTAL, "reach_c": REACH * m * TOTAL / n,
            "start_points": chain_points(q0, L), "ranks": ranks, "independent": ranks["c"] + ranks["ab"] == ranks["abc"],
            "pairs": pairs, "times": np.arange(len(self.runs["augmented"][1])) * DT, "dt": DT, "draw_every": DRAW_EVERY,
            "runs": runs,
        }


PRESETS = {
    "compatible": {"n": 6, "m": 3},
    # task c moved by (-0.3, -0.2): still reachable by the first m links, not together with a and b
    "conflict": {"n": 6, "m": 3, "c_shift": [-0.3, -0.2]},
    "dependent": {"n": 6, "m": 4},
}

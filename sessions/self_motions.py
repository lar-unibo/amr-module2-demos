"""
Lecture 4, demo 1 - Redundancy: self-motions and the null space (slides 3, 9, 23, 25).
=====================================================================================

A planar arm with n = 3 or 4 revolute joints; the task is the end-effector
position (m = 2) or its position and orientation (m = 3). Dragging the end
effector moves the arm with the minimum-norm joint velocities q_dot = J^# x_dot.
"Pushing" joint j means asking for q_dot_0 = e_j: the null projector keeps only
N e_j, a self-motion that leaves the end effector where it is (J N = 0).

The slider follows the self-motion from the configuration where the drag
ended: it starts along N e_j and keeps projecting its previous direction onto
the null space, d <- N d / |N d| (the parameter s is the length of the path in
joint space, in rad). A first-order correction J^# (x_anchor - x) removes the
integration drift. With one degree of redundancy (n - m = 1) the path is the
whole self-motion loop through the configuration, as on slide 3.
"""
from __future__ import annotations

import numpy as np

from course.redundancy import (chain_points, link_jacobian, link_position, null_projector, orientation,
                               orientation_jacobian, pinv, rank)

from .common import Session

LENGTHS = {3: np.ones(3), 4: np.full(4, 0.75)}            # reach 3 for both
TASKS = ("position", "pose")
S_MAX, S_STEP, SUBSTEPS = 4.5, 0.05, 3                    # self-motion: path length (rad) each way
REACH = 0.97                                              # draggable targets stay inside the workspace
PRESETS = {
    # slide 3: configuration A of the figure, end effector at (1.9, 1.0)
    "slide": {"n": 3, "task": "position", "q": np.radians([51.82, 7.08, -98.94])},
    "stretched": {"n": 3, "task": "position", "q": np.array([0.35, 0.06, 0.05])},
    "pose": {"n": 3, "task": "pose", "q": np.array([0.6, 0.9, 0.7])},
    "four": {"n": 4, "task": "position", "q": np.array([0.9, -0.5, -0.7, -0.6])},
}


class SelfMotionSession(Session):

    def __init__(self, preset: str = "slide"):
        self.joint = 0
        self.act_preset(preset if preset in PRESETS else "slide")

    # ------------------------------------------------------------------ actions
    def act_reset(self):
        self.joint = 0
        return self.act_preset("slide")

    def act_preset(self, name: str):
        spec = PRESETS[name]
        self.preset, self.n, self.task = name, spec["n"], spec["task"]
        self.joint = min(self.joint, self.n - 1)
        self._anchor(spec["q"])
        return self.state()

    def act_set(self, n=None, task=None, joint=None):
        if task is not None:
            if task not in TASKS:
                raise KeyError(f"unknown task: {task}")
            self.task = task
        if n is not None and int(n) != self.n:
            if int(n) not in LENGTHS:
                raise KeyError(f"n must be 3 or 4: {n}")
            q = self.q
            self.n = int(n)
            self.joint = min(self.joint, self.n - 1)
            self._anchor(np.r_[q, -0.5] if self.n == 4 else np.r_[q[:2], q[2] + q[3]])
        if joint is not None:
            self.joint = int(np.clip(joint, 0, self.n - 1))
        self.preset = None
        self._anchor(self.q)
        return self.state()

    def act_drag(self, x: float, y: float):
        """Move the end effector toward (x, y) with minimum-norm steps q += J^# dx (orientation kept for m = 3)."""
        L = self.lengths
        target = np.array([x, y], float)
        r = np.linalg.norm(target)
        if r > REACH * L.sum():
            target *= REACH * L.sum() / r
        q = self.q.copy()
        phi = orientation(q)
        for _ in range(40):
            err = target - link_position(q, L)
            step = np.linalg.norm(err)
            if step < 1e-9:
                break
            if step > 0.05:
                err *= 0.05 / step
            J, e = self._jacobian(q), err
            if self.task == "pose":
                e = np.r_[err, phi - orientation(q)]
            q = q + pinv(J, eps=0.05, damping=0.05) @ e
        self.preset = None
        self._anchor(q)
        return self.state()

    def act_self_motion(self, s: float):
        """Configuration at parameter s along the self-motion of the pushed joint."""
        self.s = float(np.clip(s, -S_MAX, S_MAX))
        i = int(round((self.s + S_MAX) / S_STEP))
        self.q = self.path[i].copy()
        return self.state()

    # ------------------------------------------------------------------ helpers
    @property
    def lengths(self):
        return LENGTHS[self.n]

    @property
    def m(self):
        return 2 if self.task == "position" else 3

    def _jacobian(self, q):
        J = link_jacobian(q, self.lengths)
        return J if self.task == "position" else np.vstack([J, orientation_jacobian(self.n)])

    def _task(self, q):
        x = link_position(q, self.lengths)
        return x if self.task == "position" else np.r_[x, orientation(q)]

    def _anchor(self, q):
        """New starting configuration of the self-motion; integrate the self-motion both ways."""
        self.q = np.asarray(q, float).copy()
        self.anchor, self.s = self.q.copy(), 0.0
        x0 = self._task(self.anchor)
        e = np.eye(self.n)[self.joint]
        count = int(round(S_MAX / S_STEP))
        h = S_STEP / SUBSTEPS
        branches = []
        for sign in (1.0, -1.0):
            q = self.anchor.copy()
            d = sign * e
            out = []
            for _ in range(count):
                for _ in range(SUBSTEPS):
                    J = self._jacobian(q)
                    Nd = null_projector(J) @ d          # the exact projector: N = 0 when rank J = n
                    norm = np.linalg.norm(Nd)
                    if norm < 1e-9:                     # no redundancy left: the arm cannot self-move
                        break
                    d = Nd / norm
                    q = q + h * d + pinv(J, eps=0.05, damping=0.05) @ (x0 - self._task(q))   # drift correction
                out.append(q.copy())
            branches.append(out)
        self.path = np.array(branches[1][::-1] + [self.anchor] + branches[0])

    # ------------------------------------------------------------------ state
    def state(self) -> dict:
        q, L, n = self.q, self.lengths, self.n
        J = self._jacobian(q)
        Jp = pinv(J)
        N = null_projector(J, Jp)
        sv = np.linalg.svd(J, compute_uv=False)
        e = np.eye(n)[self.joint]
        r = rank(J, 1e-6)
        ghosts = self.path[:: max(1, len(self.path) // 10)]
        ee_path = np.array([link_position(p, L) for p in self.path])
        return {
            "preset": self.preset, "n": n, "m": self.m, "task": self.task, "joint": self.joint,
            "lengths": L, "q": q, "points": chain_points(q, L), "ee": link_position(q, L), "phi": orientation(q),
            "J": J, "J_pinv": Jp, "N": N, "singular_values": sv, "rank": r, "null_dim": n - r,
            "inverse_sigma_min": float(1.0 / sv.min()) if sv.min() > 1e-12 else None,
            "check_JN": float(np.abs(J @ N).max()), "check_NN": float(np.abs(N @ N - N).max()),
            "push": e, "push_null": N @ e, "push_range": Jp @ J @ e,
            "ee_velocity_push": (J @ e)[:2], "ee_velocity_null": (J @ N @ e)[:2],
            "s": self.s, "s_max": S_MAX, "s_step": S_STEP,
            "path_points": [chain_points(p, L) for p in ghosts],
            "ee_drift": float(np.abs(ee_path - ee_path[len(ee_path) // 2]).max()),
            "path_q": self.path,
            "reach": float(L.sum()),
        }

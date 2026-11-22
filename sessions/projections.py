"""
Lecture 4, demo 3 - Successive and augmented projections (slides 26-38).
========================================================================

Three scalar tasks for a robot with n = 3 joints, x_i = J_i q with constant
unit rows J_a, J_b, J_c (i = a, b, c in priority order). The rows are set by
angles: J_a = e_x; J_b in the xy plane, at an angle from J_a; J_c at an
azimuth and an elevation above that plane. Linear tasks keep the analysis of
slides 33-38 exact: M is constant and x~_dot = -M x~ for both methods
(slide 34), so the errors converge exactly when the eigenvalues of M have
positive real parts, while V = |x~|^2 / 2 decreases for every x~ only when
the symmetric part of M is positive definite.

The targets are those of q* = 0, shifted by `offset` for task c: with
independent tasks every target is reachable (three equations, three joints);
with c dependent on a and b, an offset makes task c conflict with them.
"""
from __future__ import annotations

import numpy as np

from course.redundancy import (eigenvalues, m_matrix, projectors, pinv, relationship, row_space_angle,
                               symmetric_eigenvalues)

from .common import Session

DT, T_END = 0.01, 25.0
Q0 = np.array([0.9, -0.7, 0.8])
DIVERGED = 1e3
SAMPLE = 4
METHODS = ("successive", "augmented")
PRESETS = {
    # slide 31 examples (speaker notes), and the cases of slides 36-38
    "orthogonal": {"ab": 90.0, "azimuth": 0.0, "elevation": 90.0, "gains": [1.0, 1.0, 1.0], "offset": 0.0},
    "a-perp-b": {"ab": 90.0, "azimuth": 30.0, "elevation": 30.0, "gains": [1.0, 1.0, 1.0], "offset": 0.0},
    "independent": {"ab": 60.0, "azimuth": 30.0, "elevation": 30.0, "gains": [1.0, 1.0, 1.0], "offset": 0.0},
    "unstable": {"ab": 60.0, "azimuth": 30.0, "elevation": 10.0, "gains": [1.0, 1.0, 20.0], "offset": 0.0},
    "b-perp-c": {"ab": 60.0, "azimuth": -30.0, "elevation": 30.0, "gains": [1.0, 1.0, 1.0], "offset": 0.0},
    "dependent": {"ab": 60.0, "azimuth": 120.0, "elevation": 0.0, "gains": [1.0, 1.0, 1.0], "offset": 0.4},
}


def rows(ab, azimuth, elevation):
    t, g, e = np.radians([ab, azimuth, elevation])
    return [np.array([[1.0, 0.0, 0.0]]), np.array([[np.cos(t), np.sin(t), 0.0]]),
            np.array([[np.cos(g) * np.cos(e), np.sin(g) * np.cos(e), np.sin(e)]])]


class ProjectionsSession(Session):

    def __init__(self, preset: str = "independent"):
        self.act_preset(preset if preset in PRESETS else "independent")

    def act_reset(self):
        return self.act_preset("independent")

    def act_preset(self, name: str):
        spec = PRESETS[name]
        self.preset = name
        self.ab, self.azimuth, self.elevation = spec["ab"], spec["azimuth"], spec["elevation"]
        self.gains, self.offset = list(spec["gains"]), spec["offset"]
        return self.state()

    def act_set(self, ab=None, azimuth=None, elevation=None, ka=None, kb=None, kc=None, offset=None):
        if ab is not None:
            self.ab = float(np.clip(ab, 0.0, 180.0))
        if azimuth is not None:
            self.azimuth = float(np.clip(azimuth, -180.0, 180.0))
        if elevation is not None:
            self.elevation = float(np.clip(elevation, 0.0, 90.0))
        for i, k in enumerate((ka, kb, kc)):
            if k is not None:
                self.gains[i] = float(np.clip(k, 0.1, 30.0))
        if offset is not None:
            self.offset = float(np.clip(offset, -1.0, 1.0))
        self.preset = None
        return self.state()

    # ------------------------------------------------------------------ simulation
    def _simulate(self, Js, targets, method):
        """Euler integration of q_dot = sum P_i J_i^# k_i x~_i; stops if the error explodes."""
        P = projectors(Js, method)
        G = np.hstack([Pi @ pinv(J) * k for Pi, J, k in zip(P, Js, self.gains)])     # q_dot = G x~
        J = np.vstack(Js)
        q = Q0.copy()
        Q, E = [q.copy()], [targets - J @ q]
        status = "running"
        for _ in range(int(round(T_END / DT))):
            q = q + DT * G @ E[-1]
            Q.append(q.copy())
            E.append(targets - J @ q)
            if np.linalg.norm(E[-1]) > DIVERGED:
                status = "diverges"
                break
        E = np.array(E)
        return {"q": np.array(Q)[::SAMPLE], "errors": np.abs(E)[::SAMPLE], "V": 0.5 * np.sum(E ** 2, axis=1)[::SAMPLE],
                "final": np.abs(E[-1]), "status": status, "steps": len(E)}

    # ------------------------------------------------------------------ state
    def state(self) -> dict:
        Js = rows(self.ab, self.azimuth, self.elevation)
        J = np.vstack(Js)
        targets = np.array([0.0, 0.0, self.offset])
        goal = pinv(J) @ targets                                  # q* (least squares if c is dependent)
        Ks = [np.eye(1) * k for k in self.gains]
        pairs = {}
        for key, (A, B) in {"ab": (Js[0], Js[1]), "ac": (Js[0], Js[2]), "bc": (Js[1], Js[2]),
                            "c_ab": (np.vstack(Js[:2]), Js[2])}.items():
            r = relationship(A, B)
            pairs[key] = {"kind": r["kind"], "angle": r["angle"], "ranks": r["ranks"]}
        methods = {}
        for method in METHODS:
            M = m_matrix(Js, Ks, method)
            re, im = eigenvalues(M)
            sim = self._simulate(Js, targets, method)
            if sim["status"] != "diverges":          # x~_dot = -M x~: the eigenvalues decide
                sim["status"] = ("diverges" if re.min() < -1e-9 else "stalls" if re.min() < 1e-9 else "converges")
            methods[method] = {
                "M": M, "eig_re": re, "eig_im": im, "sym_eig": symmetric_eigenvalues(M),
                "projector_c": projectors(Js, method)[2], **sim,
            }
        diff = float(np.abs(methods["successive"]["projector_c"] - methods["augmented"]["projector_c"]).max())
        return {
            "preset": self.preset, "ab": self.ab, "azimuth": self.azimuth, "elevation": self.elevation,
            "gains": self.gains, "offset": self.offset, "dt": DT, "sample": SAMPLE,
            "rows": J, "targets": targets, "goal": goal, "q0": Q0, "pairs": pairs,
            "angle_c_plane": row_space_angle(np.vstack(Js[:2]), Js[2]),
            "same_projector": diff < 1e-9, "methods": methods,
            "times": np.arange(max(len(m["V"]) for m in methods.values())) * DT * SAMPLE,
        }

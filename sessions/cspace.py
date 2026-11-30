"""
Lecture 5, demo 1 - Configuration space of a 2R arm (slides 5, 13-14).
=====================================================================

The 2R arm among triangles: each configuration q = (theta_1, theta_2) is one
point of the C-space, the torus [0, 2 pi)^2. Every cell of a 128 x 128 grid is
checked for collision (signed distance of the links, capsules, to each
obstacle); the C-obstacles are coloured by obstacle and the free cells by
connected component (4-neighbours, with wrap-around in both joints). Joint
limits add bands of forbidden configurations (slide 13). When start and goal
are in the same component, a shortest path on the grid (8-neighbours, no
corner cutting) shows one collision-free motion.
"""
from __future__ import annotations

import numpy as np

from course.collision import (TWO_PI, arm_distances, arm_points, cell_of, grid_angles, grid_path, moved,
                              unwrap_path)

from .common import Session
from .planning_common import (GRID, LENGTHS, RADIUS, SLIDE14, SLIDE14_GOAL, SLIDE14_START, WORKSPACE, arm_cspace,
                              component_at, grid_json, joint_limit_band, obstacles_json, within_limits)

FRAMES = 120
PRESETS = {
    # three obstacles, three free components; the path wraps around theta_1 = 0
    "slide14": {"obstacles": SLIDE14, "start": SLIDE14_START, "goal": SLIDE14_GOAL, "limits": (False, False)},
    # the start in the small pocket between B and C: no path to the goal
    "disconnected": {"obstacles": SLIDE14, "start": np.radians([236.0, 180.0]), "goal": SLIDE14_GOAL,
                     "limits": (False, False)},
    # a joint limit of joint 1 cuts the wrap-around: the path of slide 14 is gone
    "limits": {"obstacles": SLIDE14, "start": SLIDE14_START, "goal": SLIDE14_GOAL, "limits": (True, False)},
    "one": {"obstacles": SLIDE14[:1], "start": SLIDE14_START, "goal": SLIDE14_GOAL, "limits": (False, False)},
}
REACH = float(LENGTHS.sum())


class CSpaceSession(Session):

    def __init__(self, preset: str = "slide14"):
        self.act_preset(preset if preset in PRESETS else "slide14")

    # ------------------------------------------------------------------ actions
    def act_reset(self):
        return self.act_preset("slide14")

    def act_preset(self, name: str):
        spec = PRESETS[name]
        self.preset = name
        self.obstacles = [dict(o) for o in spec["obstacles"]]
        self.start, self.goal = spec["start"].copy(), spec["goal"].copy()
        self.q = self.start.copy()
        self.limits = tuple(spec["limits"])
        self._update()
        return self.state()

    def act_set_q(self, q):
        self.q = np.mod(np.asarray(q, float), TWO_PI)
        return self.state(full=False)

    def act_set_endpoint(self, which: str, q):
        if which not in ("start", "goal"):
            raise KeyError(f"unknown endpoint: {which}")
        setattr(self, which, np.mod(np.asarray(q, float), TWO_PI))
        self.q = getattr(self, which).copy()
        self.preset = None
        self._update(grid=False)
        return self.state()

    def act_move_obstacle(self, index: int, x: float, y: float):
        p = np.array([x, y], float)
        r = np.linalg.norm(p)
        if r > REACH + 0.3:
            p *= (REACH + 0.3) / r
        if r < 0.35:                                   # keep the base free
            p = p * 0.35 / max(r, 1e-9) if r > 1e-9 else np.array([0.35, 0.0])
        self.obstacles[int(index)] = moved(self.obstacles[int(index)], p)
        self.preset = None
        self._update()
        return self.state()

    def act_set(self, limit1=None, limit2=None):
        l1, l2 = self.limits
        self.limits = (l1 if limit1 is None else bool(limit1), l2 if limit2 is None else bool(limit2))
        self.preset = None
        self._update()
        return self.state()

    # ------------------------------------------------------------------ computations
    def _update(self, grid: bool = True):
        if grid:
            self.grid = arm_cspace(self.obstacles, GRID, extra=joint_limit_band(*self.limits, GRID))
        g = self.grid
        free = g["mask"] == 0
        self.start_component = component_at(g, self.start)
        self.goal_component = component_at(g, self.goal)
        self.path = None
        if self.start_component >= 0 and self.start_component == self.goal_component:
            cells = grid_path(free, cell_of(self.start, GRID), cell_of(self.goal, GRID))
            if cells is not None:
                th = grid_angles(GRID)
                Q = np.array([[th[i], th[j]] for i, j in cells])
                Q = np.vstack([self.start, Q[1:-1], self.goal]) if len(Q) > 2 else np.array([self.start, self.goal])
                self.path = Q

    def _path_frames(self):
        if self.path is None:
            return None, None
        U = unwrap_path(self.path)
        seg = np.linalg.norm(np.diff(U, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        t = np.linspace(0.0, s[-1], FRAMES)
        Qf = np.column_stack([np.interp(t, s, U[:, i]) for i in range(2)])
        return np.mod(Qf, TWO_PI), arm_points(Qf, LENGTHS), float(s[-1])

    # ------------------------------------------------------------------ state
    def state(self, full: bool = True) -> dict:
        sd = arm_distances(self.q[None], LENGTHS, RADIUS, self.obstacles)[0][0] if self.obstacles else np.zeros((2, 0))
        per_obstacle = sd.min(axis=0) if self.obstacles else np.zeros(0)
        hit = [obstacles_json(self.obstacles)[i]["name"] for i in range(len(self.obstacles)) if per_obstacle[i] <= 0]
        limits_ok = within_limits(self.q, *self.limits)
        out = {
            "preset": self.preset, "q": self.q, "points": arm_points(self.q, LENGTHS),
            "sd": per_obstacle, "hit": hit, "in_limits": limits_ok, "free": not hit and limits_ok,
            "component": component_at(self.grid, self.q),
        }
        if not full:
            return out
        frames = self._path_frames()
        out.update({
            "lengths": LENGTHS, "radius": RADIUS, "workspace": WORKSPACE, "obstacles": obstacles_json(self.obstacles),
            "limits": list(self.limits), "grid": grid_json(self.grid),
            "start": self.start, "goal": self.goal,
            "start_points": arm_points(self.start, LENGTHS), "goal_points": arm_points(self.goal, LENGTHS),
            "start_component": self.start_component, "goal_component": self.goal_component,
            "connected": self.path is not None,
            "path": self.path, "path_q": frames[0], "path_points": frames[1],
            "path_length": frames[2] if self.path is not None else None,
        })
        return out

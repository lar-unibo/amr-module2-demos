"""
Lecture 5, demo 3 - RRT: sampler, nearest node, local planner; bidirectional RRT (slides 22-28).
===============================================================================================

Algorithm 10.3 of Modern Robotics on two spaces: a point robot in [0, 10]^2
among polygons and discs, or the 2R arm of demo 1 (C = torus). One iteration
samples x_samp (uniform, with a goal bias), finds x_nearest (Euclidean
distance, on the torus for the arm), moves a distance d toward x_samp to x_new
(straight-line local planner) and adds it if the motion is collision-free; the
goal set is a disc of radius d around x_goal. The "random node" sampler of
slide 25 applies a random motion of length d to a random node of the tree.
Bidirectional: the RRT-Connect form of slide 28. Every run has a seed, so a
preset (and a link with &seed=) always grows the same tree.
"""
from __future__ import annotations

import numpy as np

from course.collision import arm_points, unwrap_path
from course.sampling import RRT, ArmSpace, PlaneSpace, explored_fraction, path_length

from .common import Session
from .planning_common import (GRID, LENGTHS, PLANE, RADIUS, SLIDE14, SLIDE14_GOAL, SLIDE14_START, WORKSPACE,
                              arm_cspace, grid_json, obstacles_json, plane_obstacles)

BATCH = 20                       # iterations per call of the page's runner
MAX_NODES = 5000
FRAMES = 100
SAMPLERS = ("uniform", "random-node")
PRESETS = {
    # slide 25 (Modern Robotics, Fig. 10.17): 2000 nodes from the centre, no obstacles, no goal
    "random-node": {"scene": "open", "start": [5.0, 5.0], "goal": None, "step": 0.25, "goal_bias": 0.0,
                    "sampler": "random-node", "bidirectional": False, "max_nodes": 2000, "seed": 1},
    "uniform": {"scene": "open", "start": [5.0, 5.0], "goal": None, "step": 0.25, "goal_bias": 0.0,
                "sampler": "uniform", "bidirectional": False, "max_nodes": 2000, "seed": 1},
    "forest": {"scene": "forest", "start": [0.8, 0.8], "goal": [9.2, 9.2], "step": 0.4, "goal_bias": 0.05,
               "sampler": "uniform", "bidirectional": False, "max_nodes": 3000, "seed": 3},
    "bidirectional": {"scene": "forest", "start": [0.8, 0.8], "goal": [9.2, 9.2], "step": 0.4, "goal_bias": 0.05,
                      "sampler": "uniform", "bidirectional": True, "max_nodes": 3000, "seed": 3},
    "bugtrap": {"scene": "bugtrap", "start": [3.2, 5.5], "goal": [8.5, 5.5], "step": 0.3, "goal_bias": 0.05,
                "sampler": "uniform", "bidirectional": False, "max_nodes": 5000, "seed": 2},
    "arm": {"scene": "arm", "start": SLIDE14_START.tolist(), "goal": SLIDE14_GOAL.tolist(), "step": 0.15,
            "goal_bias": 0.05, "sampler": "uniform", "bidirectional": False, "max_nodes": 3000, "seed": 4},
}
LIMITS = {"step": (0.05, 1.5), "goal_bias": (0.0, 0.5), "max_nodes": (100, MAX_NODES)}


class RRTSession(Session):

    def __init__(self, preset: str = "forest", seed: int | None = None):
        self.act_preset(preset if preset in PRESETS else "forest")
        if seed is not None:
            self.seed = int(seed)
            self._restart()

    # ------------------------------------------------------------------ actions
    def act_reset(self):
        self._restart()
        return self.state()

    def act_preset(self, name: str):
        spec = PRESETS[name]
        self.preset = name
        self.scene = spec["scene"]
        self.start = np.array(spec["start"], float)
        self.goal = None if spec["goal"] is None else np.array(spec["goal"], float)
        self.step, self.goal_bias = spec["step"], spec["goal_bias"]
        self.sampler, self.bidirectional = spec["sampler"], spec["bidirectional"]
        self.max_nodes, self.seed = spec["max_nodes"], spec["seed"]
        self._build_space()
        self._restart()
        return self.state()

    def act_set(self, step=None, goal_bias=None, sampler=None, bidirectional=None, max_nodes=None, seed=None):
        if step is not None:
            self.step = float(np.clip(step, *LIMITS["step"]))
        if goal_bias is not None:
            self.goal_bias = float(np.clip(goal_bias, *LIMITS["goal_bias"]))
        if sampler is not None:
            if sampler not in SAMPLERS:
                raise KeyError(f"unknown sampler: {sampler}")
            self.sampler = sampler
        if bidirectional is not None:
            self.bidirectional = bool(bidirectional)
        if max_nodes is not None:
            self.max_nodes = int(np.clip(max_nodes, *LIMITS["max_nodes"]))
        if seed is not None:
            self.seed = int(seed)
        self.preset = None
        self._restart()
        return self.state()

    def act_new_seed(self):
        self.seed = (self.seed * 7919 + 17) % 100003
        self._restart()
        return self.state()

    def act_set_endpoint(self, which: str, q):
        if which not in ("start", "goal"):
            raise KeyError(f"unknown endpoint: {which}")
        q = self.space.normalize(np.asarray(q, float))
        if not self.space.torus:
            q = np.clip(q, self.space.lo, self.space.hi)
        setattr(self, which, q)
        self.preset = None
        self._restart()
        return self.state()

    def act_step(self):
        """One iteration of the while loop (lines 3-9)."""
        if not self.done:
            self.planner.iterate()
        return self.state()

    def act_grow(self, n: int = 1):
        """n batches of iterations (for the page's runner), until a solution or the maximum size."""
        if not self.done:
            self.planner.run(int(n) * BATCH, max_nodes=self.max_nodes)
        return self.state()

    # ------------------------------------------------------------------ helpers
    def _build_space(self):
        if self.scene == "arm":
            self.obstacles = [dict(o) for o in SLIDE14]
            self.space = ArmSpace(LENGTHS, RADIUS, self.obstacles)
            self.grid = arm_cspace(self.obstacles, GRID)
        else:
            self.obstacles = plane_obstacles(self.scene)
            self.space = PlaneSpace(PLANE, self.obstacles)
            self.grid = None

    def _restart(self):
        self.planner = RRT(self.space, self.start, self.goal, self.step, goal_bias=self.goal_bias,
                           sampler=self.sampler, bidirectional=self.bidirectional, seed=self.seed)
        ends = [("start", self.start)] + ([("goal", self.goal)] if self.goal is not None else [])
        bad = [name for name, q in ends if not self.space.free_points(q)[0]]
        self.blocked = f"the {' and the '.join(bad)} {'is' if len(bad) == 1 else 'are'} in collision" if bad else None

    @property
    def done(self) -> bool:
        P = self.planner
        return (self.blocked is not None or P.solution is not None or P.nodes >= self.max_nodes
                or P.iterations >= 50 * self.max_nodes)

    # ------------------------------------------------------------------ state
    def state(self) -> dict:
        P = self.planner
        trees = [{"nodes": t.X[:t.n], "parents": t.parent[:t.n]} for t in P.trees]
        out = {
            "preset": self.preset, "scene": self.scene, "torus": self.space.torus,
            "start": self.start, "goal": self.goal, "goal_radius": P.goal_radius,
            "step": self.step, "goal_bias": self.goal_bias, "sampler": self.sampler,
            "bidirectional": bool(P.bidirectional), "max_nodes": self.max_nodes, "seed": self.seed,
            "obstacles": obstacles_json(self.obstacles),
            "trees": trees, "nodes": P.nodes, "iterations": P.iterations, "rejected": P.rejected,
            "last": P.last, "solved": P.solution is not None, "done": self.done, "blocked": self.blocked,
            "path": P.solution, "path_length": path_length(self.space, P.solution) if P.solution is not None else None,
        }
        if self.space.torus:
            out.update({"rect": {"x0": 0, "x1": 2 * np.pi, "y0": 0, "y1": 2 * np.pi}, "grid": grid_json(self.grid),
                        "lengths": LENGTHS, "radius": RADIUS, "workspace": WORKSPACE,
                        "start_points": arm_points(self.start, LENGTHS), "goal_points": arm_points(self.goal, LENGTHS)})
            if P.solution is not None:
                U = unwrap_path(P.solution)
                seg = np.linalg.norm(np.diff(U, axis=0), axis=1)
                s = np.concatenate([[0.0], np.cumsum(seg)])
                t = np.linspace(0.0, s[-1], FRAMES)
                Qf = np.column_stack([np.interp(t, s, U[:, i]) for i in range(2)])
                out["path_points"] = arm_points(Qf, LENGTHS)
        else:
            out["rect"] = {"x0": PLANE[0], "x1": PLANE[1], "y0": PLANE[2], "y1": PLANE[3]}
            # slide 25: share of the square within 0.5 of a node, once the tree is complete
            out["explored"] = (explored_fraction(self.space, P.trees[0].X[:P.trees[0].n], 0.5)
                               if not self.obstacles and self.done else None)
        return out

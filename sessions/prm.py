"""
Lecture 5, demo 4 - PRM: roadmap construction and queries (slides 31-35).
========================================================================

Algorithm 10.4 of Modern Robotics: N free configurations (lines 1-4), each
connected to its k closest neighbours when the straight local path is free
and the edge is not already there (lines 5-12). A query connects q_start and
q_goal to the closest roadmap node with a free local path and searches the
roadmap with A* (slide 34); the roadmap is reused for every query. Samplers
(slide 35): uniform, near obstacles (a Gaussian pair: one free, one in
collision, keep the free one), and deterministic (Halton points, the
resolution increases as the roadmap grows). Point robot in [0, 10]^2 or the
2R arm of demo 1.
"""
from __future__ import annotations

import time

import numpy as np

from course.collision import arm_points, unwrap_path
from course.sampling import ArmSpace, PlaneSpace, Roadmap, sample_free

from .common import Session
from .planning_common import (GRID, LENGTHS, PLANE, RADIUS, SLIDE14, SLIDE14_GOAL, SLIDE14_START, WORKSPACE,
                              arm_cspace, grid_json, obstacles_json, plane_obstacles)

SAMPLERS = ("uniform", "near", "halton")
SIGMA = {"plane": 0.5, "arm": 0.3}            # spread of the Gaussian pairs of the "near" sampler
FRAMES = 100
PRESETS = {
    # slides 32-34: a point robot among polygons, k = 3
    "slides": {"scene": "polygons", "N": 40, "k": 3, "sampler": "uniform", "seed": 0,
               "start": [0.6, 0.6], "goal": [8.5, 6.5]},
    "dense": {"scene": "polygons", "N": 200, "k": 6, "sampler": "uniform", "seed": 0,
              "start": [0.6, 0.6], "goal": [8.5, 6.5]},
    # slide 35: a narrow passage, uniform samples miss it, samples near the obstacles find it
    "passage": {"scene": "passage", "N": 100, "k": 6, "sampler": "uniform", "seed": 0,
                "start": [1.5, 1.5], "goal": [8.5, 8.5]},
    "near": {"scene": "passage", "N": 100, "k": 6, "sampler": "near", "seed": 0,
             "start": [1.5, 1.5], "goal": [8.5, 8.5]},
    "arm": {"scene": "arm", "N": 150, "k": 6, "sampler": "uniform", "seed": 0,
            "start": SLIDE14_START.tolist(), "goal": SLIDE14_GOAL.tolist()},
}


class PRMSession(Session):

    def __init__(self, preset: str = "slides", seed: int | None = None):
        self.act_preset(preset if preset in PRESETS else "slides")
        if seed is not None:
            self.seed = int(seed)
            self._build(2)

    # ------------------------------------------------------------------ actions
    def act_reset(self):
        return self.act_preset("slides")

    def act_preset(self, name: str):
        spec = PRESETS[name]
        self.preset = name
        self.scene = spec["scene"]
        self.N, self.k, self.sampler, self.seed = spec["N"], spec["k"], spec["sampler"], spec["seed"]
        self.start, self.goal = np.array(spec["start"], float), np.array(spec["goal"], float)
        if self.scene == "arm":
            self.obstacles = [dict(o) for o in SLIDE14]
            self.space = ArmSpace(LENGTHS, RADIUS, self.obstacles)
            self.grid = arm_cspace(self.obstacles, GRID)
        else:
            self.obstacles = plane_obstacles(self.scene)
            self.space = PlaneSpace(PLANE, self.obstacles)
            self.grid = None
        self._build(2)
        return self.state()

    def act_set(self, N=None, k=None, sampler=None, seed=None):
        if N is not None:
            self.N = int(np.clip(N, 5, 500))
        if k is not None:
            self.k = int(np.clip(k, 1, 15))
        if sampler is not None:
            if sampler not in SAMPLERS:
                raise KeyError(f"unknown sampler: {sampler}")
            self.sampler = sampler
        if seed is not None:
            self.seed = int(seed)
        self.preset = None
        self._build(2)
        return self.state()

    def act_stage(self, stage: int):
        """Rebuild up to a stage: 1 = sample the nodes (lines 1-4), 2 = connect them (lines 5-12)."""
        self._build(int(np.clip(stage, 1, 2)))
        return self.state()

    def act_new_seed(self):
        self.seed = (self.seed * 7919 + 17) % 100003
        self._build(2)
        return self.state()

    def act_query(self, which: str, q):
        """Move the start or the goal and answer the query on the same roadmap."""
        if which not in ("start", "goal"):
            raise KeyError(f"unknown endpoint: {which}")
        q = self.space.normalize(np.asarray(q, float))
        if not self.space.torus:
            q = np.clip(q, self.space.lo, self.space.hi)
        setattr(self, which, q)
        self.preset = None
        self._query()
        return self.state()

    # ------------------------------------------------------------------ computations
    def _build(self, stage: int):
        t0 = time.perf_counter()
        rng = np.random.default_rng(self.seed)
        sigma = SIGMA["arm" if self.space.torus else "plane"]
        self.nodes = sample_free(self.space, self.N, self.sampler, rng, sigma)
        self.sample_ms = 1000 * (time.perf_counter() - t0)
        self.stage = stage
        self.roadmap = Roadmap(self.space, self.nodes, self.k) if stage >= 2 else None
        self.queries = 0
        self._query()

    def _query(self):
        self.answer = self.roadmap.query(self.start, self.goal) if self.roadmap is not None else None
        if self.answer is not None:
            self.queries += 1

    # ------------------------------------------------------------------ state
    def state(self) -> dict:
        R, A = self.roadmap, self.answer
        out = {
            "preset": self.preset, "scene": self.scene, "torus": self.space.torus,
            "N": self.N, "k": self.k, "sampler": self.sampler, "seed": self.seed, "stage": self.stage,
            "obstacles": obstacles_json(self.obstacles), "start": self.start, "goal": self.goal,
            "nodes": self.nodes, "sample_ms": self.sample_ms,
            "edges": np.array(R.edges, dtype=np.int64).reshape(-1, 2) if R else np.zeros((0, 2), dtype=np.int64),
            "component": R.component if R else None, "components": R.components if R else None,
            "degree": [int(R.degrees().min()), float(R.degrees().mean()), int(R.degrees().max())] if R and len(R.X) else None,
            "candidates": R.candidates if R else None, "build_ms": (self.sample_ms + R.build_ms) if R else None,
            "queries": self.queries,
        }
        if A is not None:
            out["query"] = {"path": A["path"], "length": A["length"], "start_link": A["start_link"],
                            "goal_link": A["goal_link"], "reason": A.get("reason"), "direct": bool(A.get("direct")),
                            "expanded": A["expanded"], "ms": A["query_ms"]}
        else:
            out["query"] = None
        if self.space.torus:
            out.update({"rect": {"x0": 0, "x1": 2 * np.pi, "y0": 0, "y1": 2 * np.pi}, "grid": grid_json(self.grid),
                        "lengths": LENGTHS, "radius": RADIUS, "workspace": WORKSPACE,
                        "start_points": arm_points(self.start, LENGTHS), "goal_points": arm_points(self.goal, LENGTHS)})
            if A is not None and A["path"] is not None:
                U = unwrap_path(A["path"])
                seg = np.linalg.norm(np.diff(U, axis=0), axis=1)
                s = np.concatenate([[0.0], np.cumsum(seg)])
                t = np.linspace(0.0, s[-1], FRAMES)
                out["path_points"] = arm_points(np.column_stack([np.interp(t, s, U[:, i]) for i in range(2)]), LENGTHS)
        else:
            out["rect"] = {"x0": PLANE[0], "x1": PLANE[1], "y0": PLANE[2], "y1": PLANE[3]}
        return out

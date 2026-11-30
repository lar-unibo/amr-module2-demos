"""
Lecture 5, demo 5 - TrajOpt: sequential convex optimization (slides 40-50).
==========================================================================

The 2R arm among obstacles that only the forearm can reach. The waypoints
q_1..q_K (q_1 = start fixed) minimize sum |q_{k+1} - q_k|^2 subject to
sd >= d_safe for both links and every obstacle (hinge penalties, linearized as
on slide 49); the goal is a configuration (q_K fixed) or an end-effector
position (an equality constraint, l1 penalty). course.trajopt runs the three
loops of slide 46 and records every trust-region iteration, which the page
plays back.

Initializations (slides 40, 50): the straight line in joint space (the short
way round each joint, or the long way), the path of an RRT-Connect planner, or
all the straight lines one after the other, keeping the best feasible result
(TrajOpt-Multi).
"""
from __future__ import annotations

import time

import numpy as np

from course.collision import TWO_PI, arm_points, unwrap_path, wrap_diff
from course.sampling import RRT, ArmSpace
from course.trajopt import (CHECKS, PARAMS, Problem, ik_2r, optimize, path_clearance, resample, straight_ends,
                            straight_line)

from .common import Session
from .planning_common import FOREARM, GRID, LENGTHS, RADIUS, WORKSPACE, arm_cspace, grid_json, obstacles_json, pack, quantize_sd

INITS = ("straight", "long1", "long2", "long12", "rrt")
# goal = a configuration: the four straight lines of the torus
INIT_NAMES = {"straight": "straight line", "long1": "joint 1 the long way", "long2": "joint 2 the long way",
              "long12": "both joints the long way", "rrt": "RRT-Connect path"}
# goal = an end-effector position: straight lines to the two inverse kinematics solutions
INIT_NAMES_POSITION = {"straight": "straight line to θ₂ > 0", "long1": "straight line to θ₂ < 0",
                       "long2": "to θ₂ > 0, joint 1 the long way", "long12": "to θ₂ < 0, joint 1 the long way",
                       "rrt": "RRT-Connect path"}
PRESETS = {
    # the straight line crosses the box: the optimizer pushes the forearm out
    "easy": {"start": [4.0, 69.0], "goal": [249.0, 72.0], "kind": "joint", "init": "straight"},
    # the straight line ends in a local minimum; another initialization succeeds
    "local": {"start": [292.0, 49.0], "goal": [151.0, 293.0], "kind": "joint", "init": "straight"},
    "multi": {"start": [292.0, 49.0], "goal": [151.0, 293.0], "kind": "joint", "init": "multi"},
    "rrt": {"start": [292.0, 49.0], "goal": [151.0, 293.0], "kind": "joint", "init": "rrt"},
    # the goal is an end-effector position on the other side of the box
    "position": {"start": [4.0, 69.0], "goal_point": [-0.9, 1.3], "kind": "position", "init": "straight"},
}
MAX_RECORDS = 120


class TrajOptSession(Session):

    def __init__(self, preset: str = "easy"):
        self.K, self.d_safe, self.d_check, self.check = 24, 0.05, 0.3, "motion"
        self.obstacles = [dict(o) for o in FOREARM]
        grid = arm_cspace(self.obstacles, GRID)
        self.grid = grid_json(grid)
        self.grid["sd"] = pack(quantize_sd(grid["sd"]))
        self.act_preset(preset if preset in PRESETS else "easy")

    # ------------------------------------------------------------------ actions
    def act_reset(self):
        self.K, self.d_safe, self.d_check, self.check = 24, 0.05, 0.3, "motion"
        return self.act_preset("easy")

    def act_preset(self, name: str):
        spec = PRESETS[name]
        self.preset = name
        self.start = np.radians(spec["start"])
        self.kind = spec["kind"]
        if self.kind == "joint":
            self.goal = np.radians(spec["goal"])
            self.goal_point = arm_points(self.goal, LENGTHS)[-1]
        else:
            self.goal_point = np.array(spec["goal_point"], float)
            self.goal = np.mod(ik_2r(self.goal_point, LENGTHS)[0], TWO_PI)
        self.init = spec["init"]
        self._run()
        return self.state()

    def act_set(self, K=None, d_safe=None, d_check=None, check=None, kind=None):
        if K is not None:
            self.K = int(np.clip(K, 6, 40))
        if d_safe is not None:
            self.d_safe = float(np.clip(d_safe, 0.0, 0.2))
        if d_check is not None:
            self.d_check = float(np.clip(d_check, 0.05, 0.6))
        self.d_check = max(self.d_check, self.d_safe + 0.02)
        if check is not None:
            if check not in CHECKS:
                raise KeyError(f"unknown check: {check}")
            self.check = check
        if kind is not None:
            if kind not in ("joint", "position"):
                raise KeyError(f"unknown goal: {kind}")
            self.kind = kind
        self.preset = None
        self._run()
        return self.state()

    def act_initialize(self, init: str):
        if init not in INITS and init != "multi":
            raise KeyError(f"unknown initialization: {init}")
        self.init = init
        self.preset = None
        self._run()
        return self.state()

    def act_set_endpoint(self, which: str, q):
        if which not in ("start", "goal"):
            raise KeyError(f"unknown endpoint: {which}")
        setattr(self, which, np.mod(np.asarray(q, float), TWO_PI))
        if which == "goal":
            self.goal_point = arm_points(self.goal, LENGTHS)[-1]
        self.preset = None
        self._run()
        return self.state()

    def act_set_goal_point(self, x: float, y: float):
        p = np.array([x, y], float)
        r = np.linalg.norm(p)
        lo, hi = abs(LENGTHS[0] - LENGTHS[1]) + 0.02, LENGTHS.sum() - 0.02
        self.goal_point = p * np.clip(r, lo, hi) / max(r, 1e-9)
        self.goal = self._nearest_ik(self.goal_point)
        self.kind = "position"
        self.preset = None
        self._run()
        return self.state()

    def _nearest_ik(self, point):
        """The inverse kinematics solution closest to the current joint goal."""
        sols = ik_2r(point, LENGTHS)
        d = [np.linalg.norm(wrap_diff(self.goal, q)) for q in sols]
        return np.mod(sols[int(np.argmin(d))], TWO_PI)

    # ------------------------------------------------------------------ runs
    def _problem(self, goal):
        target = self.goal_point if self.kind == "position" else goal
        return Problem(LENGTHS, RADIUS, self.obstacles, self.start, target, self.kind, K=self.K,
                       d_safe=self.d_safe, d_check=self.d_check, check=self.check)

    @property
    def names(self):
        return INIT_NAMES if self.kind == "joint" else INIT_NAMES_POSITION

    def _ends(self):
        """End configurations of the straight-line initializations, in the order of INITS. For an end-effector
        goal: the two inverse kinematics solutions (theta_2 > 0 first), then the same with joint 1 the long way."""
        if self.kind == "joint":
            return straight_ends(self.start, self.goal)
        sols = ik_2r(self.goal_point, LENGTHS)
        ends = [self.start + wrap_diff(self.start, s) for s in sols]
        return ends + [e + np.array([-np.sign(e[0] - self.start[0] or 1) * TWO_PI, 0.0]) for e in ends]

    def _initial(self, init):
        if init == "rrt":
            space = ArmSpace(LENGTHS, RADIUS, self.obstacles)
            goal = self.goal if self.kind == "joint" else self._ends()[0]
            planner = RRT(space, self.start, goal, 0.15, bidirectional=True, seed=1).run(4000, max_nodes=4000)
            if planner.solution is None:
                return None, None
            U = unwrap_path(planner.solution)
            U = U - U[0] + self.start
            Q0 = resample(U, self.K)
            return Q0, Q0[-1]
        end = self._ends()[INITS.index(init)]
        return straight_line(self.start, end, self.K), end

    def _optimize(self, init):
        Q0, end = self._initial(init)
        if Q0 is None:
            return None
        problem = self._problem(end)
        result = optimize(problem, Q0)
        result["init"] = init
        result["problem"] = problem
        result["clearance"] = path_clearance(problem, result["Q"])
        result["init_clearance"] = path_clearance(problem, Q0)
        return result

    def _run(self):
        t0 = time.perf_counter()
        if self.init == "multi":
            runs = [r for r in (self._optimize(i) for i in INITS[:4]) if r is not None]
            feasible = [r for r in runs if r["feasible"]]
            best = min(feasible, key=lambda r: r["cost"]) if feasible else min(runs, key=lambda r: r["history"][-1]["max_violation"])
            self.table = [{"init": self.names[r["init"]], "feasible": r["feasible"], "cost": r["cost"],
                           "iterations": len(r["history"]) - 1, "ms": r["ms"], "chosen": r is best} for r in runs]
            self.result = best
        else:
            self.result = self._optimize(self.init)
            self.table = None
        self.total_ms = 1000 * (time.perf_counter() - t0)

    # ------------------------------------------------------------------ state
    def _records(self):
        R = self.result
        history = R["history"]
        if len(history) > MAX_RECORDS:                 # keep the first, the last and an even subset
            keep = np.unique(np.linspace(0, len(history) - 1, MAX_RECORDS).round().astype(int))
            history = [history[i] for i in keep]
        problem = R["problem"]
        out = []
        for rec in history:
            Q = rec["Q"]
            sd, pa, pb, _ = problem.collisions(Q)          # the pairs reported at the waypoints (for the picture)
            on = sd < problem.d_check
            c = {"sd": sd, "pa": pa, "pb": pb}
            out.append({
                "Q": Q, "wrapped": np.mod(Q, TWO_PI), "points": arm_points(Q, LENGTHS),
                "mu": rec["mu"], "s": rec["s"], "s_used": rec.get("s_used"), "cost": rec["cost"],
                "violation": rec["violation"], "max_violation": rec["max_violation"], "merit": rec["merit"],
                "event": rec["event"], "accepted": rec.get("accepted"), "ratio": rec.get("ratio"),
                "model_improve": rec.get("model_improve"), "true_improve": rec.get("true_improve"),
                "loops": [rec.get("penalty"), rec.get("convexify"), rec.get("trust")], "active": rec.get("active"),
                "pairs": {"pa": c["pa"][on], "pb": c["pb"][on], "sd": c["sd"][on]},
                "min_sd": float(c["sd"].min()) if len(c["sd"]) else None,
            })
        return out

    def state(self) -> dict:
        R = self.result
        out = {
            "preset": self.preset, "K": self.K, "d_safe": self.d_safe, "d_check": self.d_check, "check": self.check,
            "kind": self.kind, "init": self.init, "inits": [{"value": i, "label": self.names[i]} for i in INITS],
            "lengths": LENGTHS, "radius": RADIUS, "workspace": WORKSPACE, "obstacles": obstacles_json(self.obstacles),
            "grid": self.grid, "start": self.start, "goal": self.goal, "goal_point": self.goal_point,
            "start_points": arm_points(self.start, LENGTHS), "goal_points": arm_points(self.goal, LENGTHS),
            "params": PARAMS, "table": self.table, "total_ms": self.total_ms,
        }
        if R is None:
            out.update({"status": "no initialization (RRT-Connect found no path)", "records": [], "feasible": False})
            return out
        out.update({
            "status": R["status"], "feasible": R["feasible"], "cost": R["cost"], "qps": R["qps"], "ms": R["ms"],
            "clearance": R["clearance"], "init_clearance": R["init_clearance"], "run_init": R["init"],
            "iterations": len(R["history"]) - 1, "records": self._records(),
            "ee_error": float(np.linalg.norm(arm_points(R["Q"][-1], LENGTHS)[-1] - self.goal_point)),
        })
        return out

"""
Lecture 5, demo 2 - Distance and collision detection: sphere approximation (slides 15-16).
=========================================================================================

The arm and the obstacles of demo 1. The exact geometry (capsule links, triangles)
gives the signed distance dist(q, B) (slide 15). The sphere model covers each link
with k discs (the link cut into k pieces, radius r + l / 2k) and each triangle
with the discs of a grid of n x n cells over its bounding box that touch it
(radius: half the diagonal of a cell); then (slide 16)

    dist(q, B) = min_ij |r_i(q) - b_j| - R_i - B_j.

The discs cover every point of the shapes, so the sphere distance never exceeds
the exact one: the sphere C-obstacle contains the exact C-obstacle.
"""
from __future__ import annotations

import numpy as np

from course.collision import (arm_distances, arm_points, cell_of, components, cspace_grid, link_spheres, moved,
                              shape_spheres, sphere_distance, sphere_grid)

from .common import Session
from .planning_common import (LENGTHS, RADIUS, SLIDE14, SLIDE14_GOAL, SLIDE14_START, WORKSPACE, obstacles_json, pack)

GRID = 96                      # cells per joint of the C-space comparison
CURVE_GRID = 32                # coarser grid for the C-obstacle area as a function of k
K_MAX, SIDE_MAX = 12, 6
CONTACT = 0.005                # |dist| below this: "contact"
PRESETS = {
    # one disc per link: the free start configuration is reported in collision
    "one": {"k": 1, "side": 2, "q": SLIDE14_START},
    # the forearm 0.12 from triangle A
    "slide16": {"k": 3, "side": 3, "q": np.radians([46.0, 12.0])},
    "fine": {"k": 8, "side": 5, "q": np.radians([46.0, 12.0])},
    # the forearm touches A
    "contact": {"k": 4, "side": 4, "q": np.radians([22.0, 6.0])},
}
REACH = float(LENGTHS.sum())


def status(d: float) -> str:
    return "contact" if abs(d) <= CONTACT else ("no contact" if d > 0 else "penetration")


class SpheresSession(Session):

    def __init__(self, preset: str = "slide16"):
        self.obstacles = [dict(o) for o in SLIDE14]
        self.act_preset(preset if preset in PRESETS else "slide16")

    # ------------------------------------------------------------------ actions
    def act_reset(self):
        self.obstacles = [dict(o) for o in SLIDE14]
        return self.act_preset("slide16")

    def act_preset(self, name: str):
        spec = PRESETS[name]
        self.preset = name
        self.obstacles = [dict(o) for o in SLIDE14]
        self.k, self.side = spec["k"], spec["side"]
        self.q = spec["q"].copy()
        self._grids(exact=True, curve=True)
        return self.state()

    def act_set_q(self, q):
        self.q = np.mod(np.asarray(q, float), 2 * np.pi)
        return self.state(full=False)

    def act_set(self, k=None, side=None):
        if k is not None:
            self.k = int(np.clip(k, 1, K_MAX))
        if side is not None:
            self.side = int(np.clip(side, 1, SIDE_MAX))
        self.preset = None
        self._grids(exact=False, curve=side is not None)
        return self.state()

    def act_curve(self):
        """The C-obstacle area as a function of k (after an obstacle drag)."""
        self._curve()
        return self.state()

    def act_move_obstacle(self, index: int, x: float, y: float):
        p = np.array([x, y], float)
        r = np.linalg.norm(p)
        if r > REACH + 0.3:
            p *= (REACH + 0.3) / r
        if r < 0.35:
            p = p * 0.35 / max(r, 1e-9) if r > 1e-9 else np.array([0.35, 0.0])
        self.obstacles[int(index)] = moved(self.obstacles[int(index)], p)
        self.preset = None
        self._grids(exact=True, curve=False)         # the page asks for the curve when the drag ends
        return self.state()

    # ------------------------------------------------------------------ computations
    def _grids(self, exact: bool, curve: bool):
        if exact:
            self.exact_hit = cspace_grid(LENGTHS, RADIUS, self.obstacles, GRID)[0] > 0
            self.curve_stale = True
        sph, _ = sphere_grid(LENGTHS, RADIUS, self.obstacles, self.k, self.side, GRID)
        hit = self.exact_hit
        self.compare = (hit.astype(np.uint8) | (sph.astype(np.uint8) << 1))     # 1 exact only, 2 spheres only, 3 both
        self.exact_fraction = float(hit.mean())
        self.sphere_fraction = float(sph.mean())
        self.false_alarm = float((sph & ~hit).mean())
        self.missed = int((hit & ~sph).sum())
        self.components = (components(~hit)[1], components(~sph)[1])
        if curve:
            self._curve()

    def _curve(self):
        ex, _ = cspace_grid(LENGTHS, RADIUS, self.obstacles, CURVE_GRID)
        self.curve_exact = float((ex > 0).mean())
        self.curve = [float(sphere_grid(LENGTHS, RADIUS, self.obstacles, k, self.side, CURVE_GRID)[0].mean())
                      for k in range(1, K_MAX + 1)]
        self.curve_stale = False

    def _sphere_model(self, q, k):
        r, R, link = link_spheres(q, LENGTHS, RADIUS, k)
        parts = [shape_spheres(o, self.side) for o in self.obstacles]
        b = np.vstack([p[0] for p in parts])
        B = np.concatenate([p[1] for p in parts])
        owner = np.concatenate([np.full(len(p[1]), i) for i, p in enumerate(parts)])
        return r, R, link, b, B, owner

    # ------------------------------------------------------------------ state
    def state(self, full: bool = True) -> dict:
        q = self.q
        sd, pa, pb, _ = arm_distances(q[None], LENGTHS, RADIUS, self.obstacles)
        sd, pa, pb = sd[0], pa[0], pb[0]
        i, j = np.unravel_index(np.argmin(sd), sd.shape)
        exact = float(sd[i, j])
        r, R, link, b, B, owner = self._sphere_model(q, self.k)
        dist, si, sj = sphere_distance(r, R, b, B)
        u = (b[sj] - r[si]) / max(np.linalg.norm(b[sj] - r[si]), 1e-12)
        curve_q = [sphere_distance(*_pair(self._sphere_model(q, k)))[0] for k in range(1, K_MAX + 1)]
        start_hit = [sphere_distance(*_pair(self._sphere_model(x, self.k)))[0] <= 0 for x in (SLIDE14_START, SLIDE14_GOAL)]
        out = {
            "preset": self.preset, "q": q, "k": self.k, "side": self.side, "points": arm_points(q, LENGTHS),
            "exact": exact, "exact_status": status(exact), "exact_link": int(i), "exact_obstacle": int(j),
            "exact_pa": pa[i, j], "exact_pb": pb[i, j],
            "spheres": dist, "spheres_status": status(dist),
            "robot_spheres": {"centres": r, "radii": R, "link": link},
            "sphere_pair": [int(si), int(sj)], "pair_points": [r[si] + R[si] * u, b[sj] - B[sj] * u],
            "pairs": int(len(r) * len(b)), "robot_count": int(len(r)), "obstacle_count": int(len(b)),
            "curve_q": curve_q,
            "cell": list(cell_of(q, GRID)),
        }
        if not full:
            return out
        out.update({
            "lengths": LENGTHS, "radius": RADIUS, "workspace": WORKSPACE, "obstacles": obstacles_json(self.obstacles),
            "obstacle_spheres": {"centres": b, "radii": B, "owner": owner},
            "grid": {"k": GRID, "compare": pack(self.compare)},
            "exact_fraction": self.exact_fraction, "sphere_fraction": self.sphere_fraction,
            "false_alarm": self.false_alarm, "missed": self.missed,
            "components": list(self.components),
            "curve_exact": self.curve_exact, "curve": self.curve, "curve_stale": self.curve_stale, "k_max": K_MAX,
            "start": SLIDE14_START, "goal": SLIDE14_GOAL, "endpoints_rejected": start_hit,
        })
        return out


def _pair(model):
    r, R, _, b, B, _ = model
    return r, R, b, B

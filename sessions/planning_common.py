"""
Scenes shared by the motion-planning demos of lecture 5.
=======================================================

The 2R arm (links of 1.0 and 0.8, capsules of radius 0.05, angles from the
previous link, C = [0, 2 pi)^2 with wrap-around) and its obstacle sets; the
point robot in the square [0, 10]^2. Grids travel to the page as base64 bytes
(row j = theta_2, column i = theta_1), which keeps the JSON small.
"""
from __future__ import annotations

import base64

import numpy as np

from course.collision import (TWO_PI, box, cell_of, components, cspace_grid, disc, grid_angles, polygon,
                              shape_json)

LENGTHS = np.array([1.0, 0.8])
RADIUS = 0.05
GRID = 128                                   # cells per joint of the C-space pictures
WORKSPACE = {"x0": -2.2, "x1": 2.2, "y0": -2.2, "y1": 2.2}
PLANE = (0.0, 10.0, 0.0, 10.0)

# Three triangles A, B, C: the obstacles split the free C-space into three components (slide 14).
SLIDE14 = [
    polygon([[1.5, 1.161], [1.064, 0.99], [1.43, 0.699]]),
    polygon([[-0.823, -0.054], [-1.053, -0.31], [-0.717, -0.381]]),
    polygon([[0.365, -0.794], [-0.065, -0.817], [0.17, -1.179]]),
]
SLIDE14_START = np.radians([330.0, 40.0])
SLIDE14_GOAL = np.radians([120.0, 300.0])

# Obstacles out of reach of the upper arm (nearest point > 1.25 from the base): only the
# forearm meets them, so their C-obstacles are islands, not bands.
FOREARM = [
    box([0.05, 1.6], 0.32, 0.12),
    disc([-1.5, 0.45], 0.2),
    box([1.3, -0.85], 0.12, 0.26, 0.5),
]

NAMES = "ABCDEFGH"


def pack(values) -> str:
    """uint8 array -> base64 text."""
    return base64.b64encode(np.ascontiguousarray(np.asarray(values, np.uint8)).tobytes()).decode("ascii")


def quantize_sd(sd, lo: float = -0.5, hi: float = 1.5):
    """Signed distances -> bytes 0..254 on [lo, hi] (255: no obstacle / infinite)."""
    sd = np.asarray(sd, float)
    q = np.clip(np.round((np.clip(sd, lo, hi) - lo) / (hi - lo) * 254), 0, 254)
    return np.where(np.isfinite(sd), q, 255).astype(np.uint8)


def obstacles_json(obstacles):
    return [{**shape_json(o), "name": NAMES[i]} for i, o in enumerate(obstacles)]


def arm_cspace(obstacles, k: int = GRID, extra=None):
    """C-space picture of the 2R arm: per-obstacle bitmask (bit 7: joint limits), smallest sd,
    free components (wrap-around), as packed grids."""
    mask, sd = cspace_grid(LENGTHS, RADIUS, obstacles, k)
    if extra is not None:
        mask = mask | (np.asarray(extra, bool) * 128)
    labels, count = components(mask == 0)
    sizes = np.bincount(labels[labels >= 0], minlength=count) if count else np.zeros(0, int)
    return {"mask": mask, "sd": sd, "labels": labels, "count": count, "sizes": sizes}


def grid_json(grid, k: int = GRID):
    lab = np.where(grid["labels"] >= 0, np.minimum(grid["labels"], 254), 255)
    return {"k": k, "mask": pack(grid["mask"]), "labels": pack(lab), "components": grid["count"],
            "sizes": grid["sizes"], "free_fraction": float((grid["mask"] == 0).mean())}


def component_at(grid, q, k: int = GRID) -> int:
    i, j = cell_of(q, k)
    return int(grid["labels"][j, i])


def joint_limit_band(limit1: bool, limit2: bool, k: int = GRID):
    """Cells outside the joint limits: theta_1 in [15, 345] deg, theta_2 in [-150, 150] deg."""
    th = np.degrees(grid_angles(k))
    T1, T2 = np.meshgrid(th, th)
    band = np.zeros((k, k), bool)
    if limit1:
        band |= (T1 < 15) | (T1 > 345)
    if limit2:
        band |= (T2 > 150) & (T2 < 210)
    return band


def within_limits(q, limit1: bool, limit2: bool) -> bool:
    a = np.degrees(np.mod(q, TWO_PI))
    ok = True
    if limit1:
        ok &= 15 <= a[0] <= 345
    if limit2:
        ok &= not (150 < a[1] < 210)
    return bool(ok)


def plane_obstacles(name: str):
    """Point-robot scenes in [0, 10]^2."""
    if name == "open":
        return []
    if name == "forest":
        return [box([3.0, 2.6], 1.1, 0.7, 0.3), polygon([[5.0, 5.6], [7.0, 4.8], [6.4, 6.9]]),
                disc([2.4, 6.6], 1.0), box([7.6, 2.0], 0.6, 1.3, -0.2), polygon([[4.2, 8.0], [6.0, 8.3], [5.0, 9.4]]),
                box([8.4, 7.4], 0.5, 0.9, 0.4)]
    if name == "bugtrap":                    # a U around the start, with a narrow mouth away from the goal
        return [box([3.2, 7.0], 2.2, 0.25), box([3.2, 4.0], 2.2, 0.25), box([5.4, 5.5], 0.25, 1.75),
                box([1.25, 6.42], 0.25, 0.45), box([1.25, 4.58], 0.25, 0.45)]
    if name == "passage":                    # two walls and a corridor 0.5 wide and 2 long between them
        return [box([5.0, 2.6], 1.0, 2.6), box([5.0, 7.85], 1.0, 2.15)]
    if name == "polygons":                   # several convex polygons, as in the PRM example
        return [polygon([[1.4, 3.2], [3.4, 2.4], [3.8, 4.4], [2.0, 5.0]]),
                polygon([[5.0, 1.0], [7.2, 1.6], [6.0, 3.2]]),
                polygon([[4.4, 5.2], [6.6, 4.6], [7.0, 6.6], [5.2, 7.2]]),
                polygon([[1.6, 7.0], [3.2, 6.6], [3.0, 8.8]]),
                polygon([[7.8, 7.6], [9.2, 7.0], [9.0, 9.0], [8.0, 9.2]])]
    raise KeyError(f"unknown scene: {name}")

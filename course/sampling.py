"""
Sampling-based motion planning (lecture 5, part 3): RRT, bidirectional RRT, PRM.
================================================================================

Notation of the slides (Modern Robotics, Sec. 10.5). The three components of a
sampling planner (slide 22) are methods of a space:

    collision checking     free_points(Q), free_motion(a, b)
    neighbourhood search   distances(a, X) (Euclidean, on the torus for the arm)
    local planning         steer(a, b, d): straight line from a toward b, at most d

Two spaces: a point robot in the plane (C = R^2, polygons and discs), and the
2R arm of the C-space demo (C = torus [0, 2 pi)^2, its motion checked at a
fixed angular resolution).

RRT (Algorithm 10.3, slides 24-27): sample x_samp (uniform, with a goal bias),
find x_nearest, move a distance d toward x_samp to x_new, add it if the motion is
collision-free, stop when x_new is in the goal set (a disc around x_goal).
"random node" is the strawman of slide 25: a random motion from a random node.
Bidirectional RRT (slide 28), in the RRT-Connect form: the trees alternate; the
tree that grew tries to reach the new node of the other with repeated steps.
PRM (Algorithm 10.4, slides 31-35): N free samples, each connected to its k
closest neighbours when the straight local path is free; queries connect start
and goal to the roadmap and search it with A*.
"""
from __future__ import annotations

import heapq
import time

import numpy as np

from .collision import (TWO_PI, arm_clearance, segment_shape, wrap_diff)


# ---------------------------------------------------------------- spaces
class PlaneSpace:
    """A point robot in the rectangle bounds = (x0, x1, y0, y1)."""
    torus = False

    def __init__(self, bounds, obstacles):
        self.bounds = np.asarray(bounds, float)
        self.obstacles = list(obstacles)
        self.lo, self.hi = self.bounds[[0, 2]], self.bounds[[1, 3]]
        # all the polygon edges in one array, for a fast yes / no test of motions
        polys = [o["points"] for o in self.obstacles if o["kind"] == "polygon"]
        self.E0 = np.vstack(polys) if polys else np.zeros((0, 2))
        self.E1 = np.vstack([np.roll(V, -1, axis=0) for V in polys]) if polys else np.zeros((0, 2))
        d = self.E1 - self.E0
        self.normals = np.column_stack([d[:, 1], -d[:, 0]])                  # outward (CCW polygons)
        self.starts = np.cumsum([0] + [len(V) for V in polys[:-1]]).astype(int) if polys else np.zeros(0, int)
        self.discs = [(o["center"], o["radius"]) for o in self.obstacles if o["kind"] == "disc"]

    @property
    def size(self):
        return float(np.linalg.norm(self.hi - self.lo))

    def uniform(self, rng, n: int):
        return self.lo + rng.random((n, 2)) * (self.hi - self.lo)

    def normalize(self, Q):
        return np.asarray(Q, float)

    def difference(self, a, B):
        return np.asarray(B, float) - np.asarray(a, float)

    def distances(self, a, X):
        return np.linalg.norm(self.difference(a, X), axis=-1)

    def steer(self, a, b, d: float):
        v = self.difference(a, b)
        n = np.linalg.norm(v)
        return np.asarray(b, float).copy() if n <= d else a + v * (d / n)

    def inside(self, Q):
        Q = np.atleast_2d(Q)
        return np.all((Q >= self.lo) & (Q <= self.hi), axis=1)

    def clearance(self, Q):
        Q = np.atleast_2d(np.asarray(Q, float))
        out = np.full(len(Q), np.inf)
        for shape in self.obstacles:
            out = np.minimum(out, segment_shape(Q, Q, shape)[0])
        return out

    def free_points(self, Q):
        """Inside the bounds, outside every polygon and disc (a yes / no test, faster than clearance(Q) > 0)."""
        Q = np.atleast_2d(np.asarray(Q, float))
        ok = self.inside(Q) & ~self._in_polygons(Q)
        for c, r in self.discs:
            ok &= np.linalg.norm(Q - c, axis=1) > r
        return ok

    def _in_polygons(self, P):
        if not len(self.E0):
            return np.zeros(len(P), bool)
        s = np.einsum("pk,ek->pe", P, self.normals) - np.sum(self.E0 * self.normals, axis=1)[None]
        return np.logical_and.reduceat(s <= 0, self.starts, axis=1).any(axis=1)

    def free_motions(self, A, B):
        """Straight motions A -> B (P x 2): inside the bounds, no crossing or touching of a polygon edge,
        endpoints outside the polygons, and away from the discs."""
        A, B = np.atleast_2d(np.asarray(A, float)), np.atleast_2d(np.asarray(B, float))
        ok = self.inside(A) & self.inside(B)
        if len(self.E0):
            cross = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
            e = (self.E1 - self.E0)[None]
            ab = (B - A)[:, None]
            d1, d2 = cross(e, A[:, None] - self.E0[None]), cross(e, B[:, None] - self.E0[None])
            d3, d4 = cross(ab, self.E0[None] - A[:, None]), cross(ab, self.E1[None] - A[:, None])
            ok &= ~np.any((d1 * d2 <= 0) & (d3 * d4 <= 0), axis=1)
            ok &= ~self._in_polygons(A) & ~self._in_polygons(B)
        for c, r in self.discs:
            d = B - A
            L2 = np.sum(d * d, axis=1)
            t = np.clip(np.sum((c - A) * d, axis=1) / np.where(L2 > 1e-24, L2, 1.0), 0, 1)
            ok &= np.linalg.norm(A + t[:, None] * d - c, axis=1) > r
        return ok

    def free_motion(self, a, b) -> bool:
        return bool(self.free_motions(a, b)[0])


class ArmSpace:
    """The 2R arm: C = [0, 2 pi)^2 with wrap-around; motions checked every `resolution` rad."""
    torus = True

    def __init__(self, lengths, radius, obstacles, resolution: float = 0.02):
        self.lengths, self.radius = np.asarray(lengths, float), float(radius)
        self.obstacles = list(obstacles)
        self.resolution = float(resolution)
        self.lo, self.hi = np.zeros(2), np.full(2, TWO_PI)

    @property
    def size(self):
        return float(np.pi * np.sqrt(2))

    def uniform(self, rng, n: int):
        return rng.random((n, 2)) * TWO_PI

    def normalize(self, Q):
        return np.mod(np.asarray(Q, float), TWO_PI)

    def difference(self, a, B):
        return wrap_diff(a, B)

    def distances(self, a, X):
        return np.linalg.norm(self.difference(a, X), axis=-1)

    def steer(self, a, b, d: float):
        v = self.difference(a, b)
        n = np.linalg.norm(v)
        return self.normalize(b) if n <= d else self.normalize(a + v * (d / n))

    def clearance(self, Q):
        return arm_clearance(Q, self.lengths, self.radius, self.obstacles)

    def free_points(self, Q):
        return self.clearance(Q) > 0

    def free_motions(self, A, B):
        A, B = np.atleast_2d(np.asarray(A, float)), np.atleast_2d(np.asarray(B, float))
        D = self.difference(A, B)
        steps = np.maximum(1, np.ceil(np.abs(D).max(axis=1) / self.resolution)).astype(int)
        owner = np.repeat(np.arange(len(A)), steps + 1)
        frac = np.concatenate([np.linspace(0, 1, s + 1) for s in steps])
        Q = A[owner] + frac[:, None] * D[owner]
        bad = ~self.free_points(Q)
        ok = np.ones(len(A), bool)
        ok[np.unique(owner[bad])] = False
        return ok

    def free_motion(self, a, b) -> bool:
        return bool(self.free_motions(a, b)[0])


def path_length(space, Q) -> float:
    Q = np.asarray(Q, float)
    if len(Q) < 2:
        return 0.0
    return float(np.linalg.norm(space.difference(Q[:-1], Q[1:]), axis=1).sum())


# ---------------------------------------------------------------- RRT
class Tree:
    """Nodes and parents of a search tree (root at index 0)."""

    def __init__(self, root, capacity: int):
        self.X = np.zeros((capacity, 2))
        self.X[0] = root
        self.parent = np.full(capacity, -1, dtype=np.int64)
        self.n = 1

    def add(self, x, parent: int) -> int:
        if self.n == len(self.X):                       # grow the storage
            self.X = np.vstack([self.X, np.zeros_like(self.X)])
            self.parent = np.concatenate([self.parent, np.full(len(self.parent), -1, dtype=np.int64)])
        self.X[self.n], self.parent[self.n] = x, parent
        self.n += 1
        return self.n - 1

    def path_to(self, i: int):
        out = [i]
        while self.parent[out[-1]] >= 0:
            out.append(int(self.parent[out[-1]]))
        return out[::-1]


class RRT:
    """Single-tree RRT (sampler 'uniform' or 'random-node') or bidirectional RRT ('connect').

    iterate() runs one iteration of the while loop and returns what it did, so a page
    can show x_samp, x_nearest, x_new and the lines of Algorithm 10.3."""

    def __init__(self, space, start, goal, step: float, goal_bias: float = 0.05, goal_radius: float | None = None,
                 sampler: str = "uniform", bidirectional: bool = False, seed: int = 0, capacity: int = 4096):
        """goal None: explore only (no goal sampling, no goal test)."""
        self.space = space
        self.start = space.normalize(start)
        self.goal = None if goal is None else space.normalize(goal)
        bidirectional = bool(bidirectional) and self.goal is not None
        self.step, self.goal_bias, self.sampler = float(step), float(goal_bias), sampler
        self.goal_radius = float(step if goal_radius is None else goal_radius)
        self.bidirectional = bool(bidirectional)
        self.rng = np.random.default_rng(seed)
        self.trees = [Tree(self.start, capacity)] + ([Tree(self.goal, capacity)] if bidirectional else [])
        self.active = 0                                  # tree grown in the next iteration
        self.iterations = self.rejected = 0
        self.solution = None                             # list of configurations
        self.last = None

    @property
    def nodes(self) -> int:
        return sum(t.n for t in self.trees)

    def _sample(self):
        if (self.goal is not None and self.sampler == "uniform" and not self.bidirectional
                and self.rng.random() < self.goal_bias):
            return self.goal.copy(), True
        return self.space.uniform(self.rng, 1)[0], False

    def _extend(self, tree: Tree, target):
        """Lines 4-7: nearest node, a step d toward target, add it if the motion is free."""
        i = int(np.argmin(self.space.distances(target, tree.X[:tree.n])))
        x_new = self.space.steer(tree.X[i], target, self.step)
        ok = self.space.free_motion(tree.X[i], x_new)
        j = tree.add(x_new, i) if ok else None
        return i, x_new, ok, j

    def iterate(self) -> dict:
        if self.solution is not None:
            return self.last
        self.iterations += 1
        if self.bidirectional:
            return self._iterate_connect()
        tree = self.trees[0]
        if self.sampler == "random-node":
            i = int(self.rng.integers(tree.n))
            a = self.rng.uniform(0, TWO_PI)
            x_samp = None
            x_new = self.space.normalize(tree.X[i] + self.step * np.array([np.cos(a), np.sin(a)]))
            ok = self.space.free_motion(tree.X[i], x_new)
            j = tree.add(x_new, i) if ok else None
            goal_flag = False
        else:
            x_samp, goal_flag = self._sample()
            i, x_new, ok, j = self._extend(tree, x_samp)
        if not ok:
            self.rejected += 1
        reached = bool(ok and self.goal is not None
                       and self.space.distances(self.goal, x_new[None])[0] <= self.goal_radius)
        if reached:
            self.solution = tree.X[tree.path_to(j)].copy()
        self.last = {"samp": x_samp, "goal_sample": goal_flag, "nearest": tree.X[i].copy(), "new": x_new,
                     "ok": bool(ok), "reached": reached, "tree": 0,
                     "lines": [3, 4, 5, 6] + ([7, 8] if ok else []) + ([9] if reached else [])}
        return self.last

    def _iterate_connect(self) -> dict:
        a, b = self.trees[self.active], self.trees[1 - self.active]
        x_samp = self.space.uniform(self.rng, 1)[0]
        i, x_new, ok, j = self._extend(a, x_samp)
        connect, joined = [], False
        if ok:
            target = x_new
            while True:                                  # the other tree steps toward x_new
                k, y, ok2, m = self._extend(b, target)
                if not ok2:
                    break
                connect.append(y)
                if self.space.distances(target, y[None])[0] < 1e-9:
                    joined = True
                    break
            if joined:
                pa, pb = a.X[a.path_to(j)], b.X[b.path_to(m)]
                path = np.vstack([pa, pb[::-1][1:]])
                self.solution = path if self.active == 0 else path[::-1].copy()
        else:
            self.rejected += 1
        self.last = {"samp": x_samp, "goal_sample": False, "nearest": a.X[i].copy(), "new": x_new, "ok": bool(ok),
                     "reached": joined, "tree": self.active, "connect": np.array(connect).reshape(-1, 2),
                     "lines": [3, 4, 5, 6] + ([7] if ok else [])}
        self.active = 1 - self.active
        return self.last

    def run(self, iterations: int, max_nodes: int | None = None):
        for _ in range(iterations):
            if self.solution is not None or (max_nodes is not None and self.nodes >= max_nodes):
                break
            self.iterate()
        return self


def explored_fraction(space, X, radius: float, cells: int = 40) -> float:
    """Fraction of a cells x cells grid of the space within `radius` of a tree node (slide 25)."""
    g = (np.arange(cells) + 0.5) / cells
    G = space.lo + np.column_stack([a.ravel() for a in np.meshgrid(g, g)]) * (space.hi - space.lo)
    near = np.zeros(len(G), bool)
    for start in range(0, len(X), 512):
        D = np.linalg.norm(space.difference(G[:, None], X[None, start:start + 512]), axis=-1)
        near |= D.min(axis=1) <= radius
    return float(near.mean())


# ---------------------------------------------------------------- PRM
def halton(n: int, base: int, skip: int = 0):
    """Radical inverse of skip+1 .. skip+n in the given base (deterministic, low discrepancy)."""
    out = np.zeros(n)
    for k in range(n):
        i, f, x = skip + k + 1, 1.0, 0.0
        while i > 0:
            f /= base
            x += f * (i % base)
            i //= base
        out[k] = x
    return out


def sample_free(space, n: int, sampler: str, rng, sigma: float):
    """n free configurations: 'uniform' (rejection), 'near' obstacles (Gaussian pairs),
    or 'halton' (deterministic, the resolution increases as the roadmap grows)."""
    out, tries = [], 0
    if sampler == "halton":
        skip = 0
        while len(out) < n and tries < 200:
            m = 2 * n
            Q = space.lo + np.column_stack([halton(m, 2, skip), halton(m, 3, skip)]) * (space.hi - space.lo)
            skip += m
            out.extend(Q[space.free_points(Q)][: n - len(out)])
            tries += 1
        return np.array(out[:n])
    while len(out) < n and tries < 200:
        m = 4 * n
        A = space.uniform(rng, m)
        if sampler == "near":
            B = space.normalize(A + rng.normal(0.0, sigma, A.shape))
            fa, fb = space.free_points(A), space.free_points(B)
            pick = np.where((fa & ~fb)[:, None], A, B)
            keep = fa ^ fb
            out.extend(pick[keep][: n - len(out)])
        else:
            out.extend(A[space.free_points(A)][: n - len(out)])
        tries += 1
    return np.array(out[:n])


class Roadmap:
    """PRM roadmap: nodes, undirected edges (i < j), adjacency lists, components."""

    def __init__(self, space, nodes, k: int):
        t0 = time.perf_counter()
        self.space, self.k = space, int(k)
        self.X = np.asarray(nodes, float).reshape(-1, 2)
        n = len(self.X)
        self.adjacent = [set() for _ in range(n)]
        self.candidates = 0
        if n > 1:
            D = np.linalg.norm(space.difference(self.X[:, None], self.X[None]), axis=-1)
            np.fill_diagonal(D, np.inf)
            kk = min(self.k, n - 1)
            nbr = np.argsort(D, axis=1)[:, :kk]
            pairs = {(min(i, int(j)), max(i, int(j))) for i in range(n) for j in nbr[i]}
            pairs = sorted(pairs)
            self.candidates = len(pairs)
            if pairs:
                P = np.array(pairs)
                ok = space.free_motions(self.X[P[:, 0]], self.X[P[:, 1]])
                for (i, j), good in zip(pairs, ok):
                    if good:
                        self.adjacent[i].add(j)
                        self.adjacent[j].add(i)
        self.edges = sorted((i, j) for i in range(n) for j in self.adjacent[i] if i < j)
        # edge lengths, computed once for every query
        self.length = {}
        if self.edges:
            E = np.array(self.edges)
            for (i, j), d in zip(self.edges, np.linalg.norm(space.difference(self.X[E[:, 0]], self.X[E[:, 1]]), axis=-1)):
                self.length[(i, j)] = self.length[(j, i)] = float(d)
        self.component = self._components()
        self.build_ms = 1000 * (time.perf_counter() - t0)

    def _components(self):
        n = len(self.X)
        label = np.full(n, -1, dtype=np.int64)
        count = 0
        for s in range(n):
            if label[s] >= 0:
                continue
            stack, label[s] = [s], count
            while stack:
                u = stack.pop()
                for v in self.adjacent[u]:
                    if label[v] < 0:
                        label[v] = count
                        stack.append(v)
            count += 1
        if count:                                           # largest component first
            sizes = np.bincount(label, minlength=count)
            rank = np.empty(count, dtype=np.int64)
            rank[np.argsort(-sizes, kind="stable")] = np.arange(count)
            label = rank[label]
        return label

    @property
    def components(self) -> int:
        return int(self.component.max() + 1) if len(self.component) else 0

    def degrees(self):
        return np.array([len(a) for a in self.adjacent])

    def query(self, start, goal, tries: int = 10) -> dict:
        """Connect start and goal to the closest roadmap node with a free local path, then A*."""
        t0 = time.perf_counter()
        sp = self.space
        start, goal = sp.normalize(start), sp.normalize(goal)
        out = {"start_link": None, "goal_link": None, "path": None, "length": None, "expanded": 0}
        if not (sp.free_points(start)[0] and sp.free_points(goal)[0]):
            out["reason"] = "start or goal in collision"
        elif sp.free_motion(start, goal):
            out.update(path=np.array([start, goal]), length=float(sp.distances(start, goal[None])[0]),
                       direct=True)
        elif len(self.X):
            links = []
            for q in (start, goal):
                order = np.argsort(sp.distances(q, self.X))[:tries]
                ok = sp.free_motions(np.repeat(q[None], len(order), 0), self.X[order])
                links.append(int(order[np.argmax(ok)]) if ok.any() else None)
            out["start_link"], out["goal_link"] = links
            if None in links:
                out["reason"] = "cannot connect " + ("the start" if links[0] is None else "the goal") + " to the roadmap"
            else:
                nodes, expanded = self._astar(links[0], links[1])
                out["expanded"] = expanded
                if nodes is None:
                    out["reason"] = "start and goal are linked to different components"
                else:
                    Q = np.vstack([start, self.X[nodes], goal])
                    out.update(path=Q, nodes=nodes, length=path_length(sp, Q))
        out["query_ms"] = 1000 * (time.perf_counter() - t0)
        return out

    def _astar(self, s: int, g: int):
        heuristic = self.space.distances(self.X[g], self.X).tolist()     # distance to the goal node, all nodes
        h = heuristic.__getitem__
        cost = {s: 0.0}
        prev = {}
        heap = [(h(s), s)]
        closed = set()
        while heap:
            _, u = heapq.heappop(heap)
            if u in closed:
                continue
            closed.add(u)
            if u == g:
                path = [g]
                while path[-1] != s:
                    path.append(prev[path[-1]])
                return path[::-1], len(closed)
            for v in self.adjacent[u]:
                c = cost[u] + self.length[(u, v)]
                if c < cost.get(v, np.inf) - 1e-12:
                    cost[v], prev[v] = c, u
                    heapq.heappush(heap, (c + h(v), v))
        return None, len(closed)

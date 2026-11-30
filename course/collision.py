"""
Configuration space, distance and collision detection (lecture 5, part 1).
=========================================================================

Planar scenes of the motion-planning demos. Obstacles are convex polygons
(vertices counter-clockwise) or discs. The robot is either a point in the plane
(C = R^2) or a planar arm with revolute joints, q = (theta_1, ..., theta_n),
angles measured from the previous link (lecture 4), whose links are capsules: a
segment with a radius. Both joints of the 2R arm turn without limits, so its
C-space is the torus [0, 2 pi)^2 (slide 14).

Signed distance (slide 47): sd(A, B) = distance(A, B) - penetration(A, B),
positive without contact, negative in penetration. Every distance routine
returns the closest points p_A (on the robot) and p_B (on the obstacle) and the
unit normal n pointing from A toward B, such that sd = n . (p_B - p_A)
(slide 49), also in penetration, where p_A and p_B are the deepest points.
The routines are vectorized over many segments (configurations) at once.

Sphere approximation (slide 16): the robot and the obstacles as unions of
discs that cover every point of the shapes, dist = min_ij |r_i - b_j| - R_i - B_j.
"""
from __future__ import annotations

import numpy as np

TWO_PI = 2.0 * np.pi
EPS = 1e-12


# ---------------------------------------------------------------- shapes
def polygon(points) -> dict:
    """A convex polygon, vertices made counter-clockwise."""
    V = np.asarray(points, float)
    area = 0.5 * np.sum(V[:, 0] * np.roll(V[:, 1], -1) - np.roll(V[:, 0], -1) * V[:, 1])
    return {"kind": "polygon", "points": V if area > 0 else V[::-1].copy()}


def disc(center, radius: float) -> dict:
    return {"kind": "disc", "center": np.asarray(center, float), "radius": float(radius)}


def centroid(shape) -> np.ndarray:
    return shape["center"].copy() if shape["kind"] == "disc" else shape["points"].mean(axis=0)


def moved(shape, to) -> dict:
    """The same shape with its centroid moved to `to`."""
    d = np.asarray(to, float) - centroid(shape)
    if shape["kind"] == "disc":
        return {**shape, "center": shape["center"] + d}
    return {**shape, "points": shape["points"] + d}


def shape_json(shape) -> dict:
    if shape["kind"] == "disc":
        return {"kind": "disc", "center": shape["center"], "radius": shape["radius"]}
    return {"kind": "polygon", "points": shape["points"]}


def regular(center, radius: float, sides: int, phase: float = 0.0) -> dict:
    a = phase + TWO_PI * np.arange(sides) / sides
    return polygon(np.asarray(center, float) + radius * np.column_stack([np.cos(a), np.sin(a)]))


def box(center, half_width: float, half_height: float, angle: float = 0.0) -> dict:
    c, s = np.cos(angle), np.sin(angle)
    corners = np.array([[-half_width, -half_height], [half_width, -half_height],
                        [half_width, half_height], [-half_width, half_height]])
    return polygon(np.asarray(center, float) + corners @ np.array([[c, s], [-s, c]]))


# ---------------------------------------------------------------- small vector helpers
def _dot(a, b):
    return np.sum(a * b, axis=-1)


def _perp(v):
    return np.stack([-v[..., 1], v[..., 0]], axis=-1)


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, EPS)


def wrap_diff(a, b):
    """b - a on the torus: componentwise in (-pi, pi]."""
    return -((np.asarray(a, float) - np.asarray(b, float) + np.pi) % TWO_PI - np.pi)


# ---------------------------------------------------------------- distances
def segment_segment(P0, P1, Q0, Q1):
    """Closest points of the segments P0P1 and Q0Q1 (arrays ... x 2, broadcast).

    Returns (distance, point on P, point on Q). Zero-length segments are points."""
    P0, P1, Q0, Q1 = np.broadcast_arrays(*(np.asarray(x, float) for x in (P0, P1, Q0, Q1)))
    d1, d2, r = P1 - P0, Q1 - Q0, P0 - Q0
    a, e, f = _dot(d1, d1), _dot(d2, d2), _dot(d2, r)
    c, b = _dot(d1, r), _dot(d1, d2)
    a_ok, e_ok = a > EPS, e > EPS
    a_s, e_s = np.where(a_ok, a, 1.0), np.where(e_ok, e, 1.0)
    denom = a * e - b * b
    s = np.where(denom > EPS * np.maximum(a * e, EPS), np.clip((b * f - c * e) / np.where(denom > 0, denom, 1.0), 0, 1), 0.0)
    t = (b * s + f) / e_s
    s = np.where(t < 0, np.clip(-c / a_s, 0, 1), np.where(t > 1, np.clip((b - c) / a_s, 0, 1), s))
    t = np.clip(t, 0, 1)
    # degenerate segments
    s = np.where(a_ok, s, 0.0)
    t = np.where(e_ok, np.where(a_ok, t, np.clip(f / e_s, 0, 1)), 0.0)
    s = np.where(a_ok & ~e_ok, np.clip(-c / a_s, 0, 1), s)
    cp, cq = P0 + s[..., None] * d1, Q0 + t[..., None] * d2
    return np.linalg.norm(cp - cq, axis=-1), cp, cq


def segment_polygon(P0, P1, V):
    """Signed distance between segments P0P1 (N x 2) and a convex polygon V (m x 2, CCW).

    Returns (sd, p_A on the segment, p_B on the polygon, n from A toward B)."""
    P0, P1 = np.atleast_2d(np.asarray(P0, float)), np.atleast_2d(np.asarray(P1, float))
    E0, E1 = V, np.roll(V, -1, axis=0)
    dist, cp, cq = segment_segment(P0[:, None], P1[:, None], E0[None], E1[None])        # N x m
    j = np.argmin(dist, axis=1)
    rows = np.arange(len(P0))
    d_out, pa_out, pb_out = dist[rows, j], cp[rows, j], cq[rows, j]
    n_out = _unit(pb_out - pa_out)
    # inside tests and penetration by separating axes: the edge normals and the segment normal
    normals = _unit(np.stack([(E1 - E0)[:, 1], -(E1 - E0)[:, 0]], axis=-1))          # outward, m x 2
    def inside(P):
        return np.all(_dot(P[:, None] - E0[None], normals[None]) <= 0, axis=1)

    hit = (d_out <= 1e-12) | inside(P0) | inside(P1)
    seg_n = _unit(_perp(P1 - P0))
    seg_n = np.where(np.linalg.norm(P1 - P0, axis=1)[:, None] > EPS, seg_n, normals[0])
    axes = np.concatenate([np.broadcast_to(normals[None], (len(P0), len(V), 2)), seg_n[:, None]], axis=1)   # N x (m+1) x 2
    pv = np.einsum("kd,nad->nak", V, axes)                                              # N x A x m
    ps = np.stack([_dot(P0[:, None], axes), _dot(P1[:, None], axes)], axis=-1)          # N x A x 2
    over1 = pv.max(-1) - ps.min(-1)          # move the segment along +axis
    over2 = ps.max(-1) - pv.min(-1)          # move the segment along -axis
    over = np.minimum(over1, over2)
    a = np.argmin(over, axis=1)
    pen = over[rows, a]
    u = axes[rows, a]
    first = over1[rows, a] <= over2[rows, a]
    n_in = np.where(first[:, None], -u, u)
    # witness points with p_B - p_A = sd n (slide 49): on an edge normal of the polygon the deepest
    # point of the segment is a vertex of the robot (p_A), on the segment normal the deepest point of
    # the polygon is a vertex of the obstacle (p_B); the other point is its projection on the face
    seg_pts = np.stack([P0, P1], axis=1)
    proj = ps[rows, a]                                                                   # N x 2
    k_seg = np.where(first, np.argmin(proj, axis=1), np.argmax(proj, axis=1))
    pvv = pv[rows, a]
    k_poly = np.where(first, np.argmax(pvv, axis=1), np.argmin(pvv, axis=1))
    robot_face = (a == len(V))[:, None]                                                  # axis: the segment normal
    pb_vertex = V[k_poly]
    pa_vertex = seg_pts[rows, k_seg]
    pa_in = np.where(robot_face, pb_vertex + pen[:, None] * n_in, pa_vertex)
    pb_in = np.where(robot_face, pb_vertex, pa_vertex - pen[:, None] * n_in)
    sd = np.where(hit, -pen, d_out)
    return (sd, np.where(hit[:, None], pa_in, pa_out), np.where(hit[:, None], pb_in, pb_out),
            np.where(hit[:, None], n_in, n_out))


def segment_disc(P0, P1, center, radius):
    """Signed distance between segments P0P1 (N x 2) and a disc. Same returns as segment_polygon."""
    P0, P1 = np.atleast_2d(np.asarray(P0, float)), np.atleast_2d(np.asarray(P1, float))
    c = np.asarray(center, float)
    d = P1 - P0
    L2 = _dot(d, d)
    t = np.clip(_dot(c - P0, d) / np.where(L2 > EPS, L2, 1.0), 0, 1)
    s = P0 + t[:, None] * d
    v = c - s
    dist = np.linalg.norm(v, axis=1)
    fallback = np.where(L2[:, None] > EPS, _unit(_perp(d)), np.array([1.0, 0.0]))
    n = np.where(dist[:, None] > 1e-12, v / np.maximum(dist, EPS)[:, None], fallback)
    return dist - radius, s, c - radius * n, n


def segment_shape(P0, P1, shape, radius: float = 0.0):
    """Signed distance between capsules (segment P0P1 with a radius) and a shape."""
    if shape["kind"] == "disc":
        sd, pa, pb, n = segment_disc(P0, P1, shape["center"], shape["radius"])
    else:
        sd, pa, pb, n = segment_polygon(P0, P1, shape["points"])
    return sd - radius, pa + radius * n, pb, n


# ---------------------------------------------------------------- planar arm
def arm_points(Q, lengths):
    """Base, joints and end effector for configurations Q (... x n): ... x (n+1) x 2."""
    Q = np.asarray(Q, float)
    th = np.cumsum(Q, axis=-1)
    steps = np.stack([lengths * np.cos(th), lengths * np.sin(th)], axis=-1)
    return np.concatenate([np.zeros(Q.shape[:-1] + (1, 2)), np.cumsum(steps, axis=-2)], axis=-2)


def point_jacobian(q, lengths, link: int, p):
    """2 x n Jacobian of a point p fixed to link `link` (0-based): column j <= link is z x (p - o_j)."""
    o = arm_points(q, lengths)
    J = np.zeros((2, len(q)))
    for j in range(link + 1):
        J[:, j] = [-(p[1] - o[j, 1]), p[0] - o[j, 0]]
    return J


def arm_distances(Q, lengths, radius, obstacles):
    """Signed distances of every link (capsule) of every configuration to every obstacle.

    Q: K x n. Returns sd (K x n x M), p_A, p_B, normals (K x n x M x 2)."""
    Q = np.atleast_2d(np.asarray(Q, float))
    pts = arm_points(Q, lengths)
    K, n = Q.shape
    P0, P1 = pts[:, :-1].reshape(-1, 2), pts[:, 1:].reshape(-1, 2)
    M = len(obstacles)
    sd, pa, pb, nn = np.zeros((K * n, M)), np.zeros((K * n, M, 2)), np.zeros((K * n, M, 2)), np.zeros((K * n, M, 2))
    for j, shape in enumerate(obstacles):
        sd[:, j], pa[:, j], pb[:, j], nn[:, j] = segment_shape(P0, P1, shape, radius)
    return (sd.reshape(K, n, M), pa.reshape(K, n, M, 2), pb.reshape(K, n, M, 2), nn.reshape(K, n, M, 2))


def arm_clearance(Q, lengths, radius, obstacles):
    """min over links and obstacles of sd, per configuration (K,). +inf without obstacles."""
    Q = np.atleast_2d(np.asarray(Q, float))
    if not obstacles:
        return np.full(len(Q), np.inf)
    return arm_distances(Q, lengths, radius, obstacles)[0].min(axis=(1, 2))


# ---------------------------------------------------------------- C-space grid
def grid_angles(k: int):
    """Centres of the k cells per joint on [0, 2 pi)."""
    return (np.arange(k) + 0.5) * TWO_PI / k


def cspace_grid(lengths, radius, obstacles, k: int, chunk: int = 8192):
    """The C-space of a 2R arm sampled at k x k cell centres.

    Returns (mask, sd): mask[j, i] has bit b set when the arm at
    (theta_1, theta_2) = (centre i, centre j) penetrates obstacle b (sd <= 0);
    sd[j, i] is the smallest signed distance (rows: theta_2, columns: theta_1)."""
    th = grid_angles(k)
    T1, T2 = np.meshgrid(th, th)                          # rows: theta_2
    Q = np.column_stack([T1.ravel(), T2.ravel()])
    mask = np.zeros(len(Q), dtype=np.int64)
    sd = np.full(len(Q), np.inf)
    for start in range(0, len(Q), chunk):
        part = slice(start, start + chunk)
        if obstacles:
            d = arm_distances(Q[part], lengths, radius, obstacles)[0].min(axis=1)    # per obstacle
            mask[part] = ((d <= 0) * (1 << np.arange(len(obstacles)))).sum(axis=1)
            sd[part] = d.min(axis=1)
    return mask.reshape(k, k), sd.reshape(k, k)


def cell_of(q, k: int):
    """Grid indices (i, j) = (theta_1, theta_2) of the cell containing q."""
    i, j = (np.floor(np.mod(np.asarray(q, float), TWO_PI) / (TWO_PI / k)).astype(int) % k)
    return int(i), int(j)


def components(free, wrap: tuple = (True, True)):
    """Connected components (4-neighbours) of the free cells of a grid free[j, i].

    wrap = (wrap along i, wrap along j): the torus of two revolute joints without limits.
    Returns (labels with -1 on obstacles, number of components); labels follow
    the size of the components (0 = largest)."""
    free = np.asarray(free, bool)
    rows, cols = free.shape
    parent = []

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    runs = []                                                   # per row: (start, end, id)
    for j in range(rows):
        row = free[j].astype(np.int8)
        edges = np.diff(np.concatenate([[0], row, [0]]))
        starts, ends = np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0] - 1
        mine = []
        for s, e in zip(starts, ends):
            parent.append(len(parent))
            mine.append((int(s), int(e), len(parent) - 1))
        if wrap[0] and len(mine) > 1 and mine[0][0] == 0 and mine[-1][1] == cols - 1:
            union(mine[0][2], mine[-1][2])
        runs.append(mine)

    def link(upper, lower):
        a = b = 0
        while a < len(upper) and b < len(lower):
            s1, e1, id1 = upper[a]
            s2, e2, id2 = lower[b]
            if s1 <= e2 and s2 <= e1:
                union(id1, id2)
            if e1 < e2:
                a += 1
            else:
                b += 1

    for j in range(rows - 1):
        link(runs[j], runs[j + 1])
    if wrap[1] and rows > 1:
        link(runs[-1], runs[0])
    labels = np.full(free.shape, -1, dtype=np.int64)
    roots = {}
    for j, mine in enumerate(runs):
        for s, e, rid in mine:
            labels[j, s:e + 1] = roots.setdefault(find(rid), len(roots))
    count = len(roots)
    if count:
        sizes = np.bincount(labels[labels >= 0], minlength=count)
        order = np.argsort(-sizes, kind="stable")
        rank = np.empty(count, dtype=np.int64)
        rank[order] = np.arange(count)
        labels = np.where(labels >= 0, rank[np.maximum(labels, 0)], -1)
    return labels, count


def grid_path(free, start, goal, wrap: tuple = (True, True)):
    """Shortest 8-connected path between two free cells (i, j) of free[j, i], without
    cutting obstacle corners (breadth-first, then the 1 / sqrt 2 step costs by Dijkstra).

    Returns the list of cells, or None when the cells are not connected."""
    import heapq
    free = np.asarray(free, bool)
    rows, cols = free.shape
    (si, sj), (gi, gj) = start, goal
    if not (free[sj, si] and free[gj, gi]):
        return None
    moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
             (1, 1, 2 ** 0.5), (1, -1, 2 ** 0.5), (-1, 1, 2 ** 0.5), (-1, -1, 2 ** 0.5)]

    def cell(i, j):
        if wrap[0]:
            i %= cols
        if wrap[1]:
            j %= rows
        if 0 <= i < cols and 0 <= j < rows and free[j, i]:
            return i, j
        return None

    dist = {(si, sj): 0.0}
    prev = {}
    heap = [(0.0, si, sj)]
    while heap:
        d, i, j = heapq.heappop(heap)
        if (i, j) == (gi, gj):
            break
        if d > dist[(i, j)]:
            continue
        for di, dj, w in moves:
            nxt = cell(i + di, j + dj)
            if nxt is None:
                continue
            if di and dj and (cell(i + di, j) is None or cell(i, j + dj) is None):
                continue                                         # no corner cutting
            nd = d + w
            if nd < dist.get(nxt, np.inf) - 1e-12:
                dist[nxt] = nd
                prev[nxt] = (i, j)
                heapq.heappush(heap, (nd, nxt[0], nxt[1]))
    if (gi, gj) not in dist:
        return None
    path = [(gi, gj)]
    while path[-1] != (si, sj):
        path.append(prev[path[-1]])
    return path[::-1]


def unwrap_path(Q):
    """A path on the torus as a continuous curve: consecutive differences in (-pi, pi]."""
    Q = np.asarray(Q, float)
    if len(Q) < 2:
        return Q.copy()
    return Q[0] + np.vstack([np.zeros((1, Q.shape[1])), np.cumsum(wrap_diff(Q[:-1], Q[1:]), axis=0)])


# ---------------------------------------------------------------- sphere approximation
def link_spheres(q, lengths, radius, k: int):
    """k discs per link that cover the capsule: the link split into k pieces, a disc of
    radius radius + l/(2k) at the middle of each piece. Returns (centres, radii, link index)."""
    pts = arm_points(q, lengths)
    centres, radii, link = [], [], []
    for i, l in enumerate(lengths):
        s = (np.arange(k) + 0.5) / k
        centres.append(pts[i] + s[:, None] * (pts[i + 1] - pts[i]))
        radii.append(np.full(k, radius + l / (2 * k)))
        link.append(np.full(k, i))
    return np.vstack(centres), np.concatenate(radii), np.concatenate(link)


def shape_spheres(shape, per_side: int):
    """Discs covering a shape. A disc is its own sphere; a polygon gets a grid of
    per_side x per_side cells over its bounding box, one disc of the cell's
    half-diagonal per cell that touches the polygon."""
    if shape["kind"] == "disc":
        return shape["center"][None].copy(), np.array([shape["radius"]])
    V = shape["points"]
    lo, hi = V.min(axis=0), V.max(axis=0)
    h = (hi - lo) / per_side
    ii, jj = np.meshgrid(np.arange(per_side), np.arange(per_side))
    c = lo + (np.column_stack([ii.ravel(), jj.ravel()]) + 0.5) * h
    R = 0.5 * np.linalg.norm(h)
    # a cell touches the polygon if the distance from its centre is below its half-diagonal
    sd = segment_polygon(c, c, V)[0]
    keep = sd <= R
    return c[keep], np.full(int(keep.sum()), R)


def sphere_distance(r, R, b, B):
    """Slide 16: dist = min_ij |r_i - b_j| - R_i - B_j, with the minimizing pair (i, j)."""
    D = np.linalg.norm(r[:, None] - b[None], axis=-1) - R[:, None] - B[None]
    i, j = np.unravel_index(np.argmin(D), D.shape)
    return float(D[i, j]), int(i), int(j)


def sphere_grid(lengths, radius, obstacles, k_link: int, per_side: int, k: int):
    """C-space of the 2R arm with the sphere model: mask[j, i] True when the spheres overlap."""
    th = grid_angles(k)
    T1, T2 = np.meshgrid(th, th)
    Q = np.column_stack([T1.ravel(), T2.ravel()])
    pts = arm_points(Q, lengths)                                         # K x 3 x 2
    s = (np.arange(k_link) + 0.5) / k_link
    centres = np.concatenate([pts[:, i, None] + s[None, :, None] * (pts[:, i + 1, None] - pts[:, i, None])
                              for i in range(len(lengths))], axis=1)     # K x (n k) x 2
    radii = np.concatenate([np.full(k_link, radius + l / (2 * k_link)) for l in lengths])
    bs, Bs = zip(*(shape_spheres(o, per_side) for o in obstacles)) if obstacles else ((), ())
    if not obstacles:
        return np.zeros((k, k), bool), np.full((k, k), np.inf)
    b, B = np.vstack(bs), np.concatenate(Bs)
    best = np.full(len(Q), np.inf)
    for start in range(0, len(b), 64):
        D = np.linalg.norm(centres[:, :, None] - b[None, None, start:start + 64], axis=-1) \
            - radii[None, :, None] - B[None, None, start:start + 64]
        best = np.minimum(best, D.min(axis=(1, 2)))
    return (best <= 0).reshape(k, k), best.reshape(k, k)

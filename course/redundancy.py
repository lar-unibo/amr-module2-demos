"""
Redundant robots and task priority (lecture 4).
===============================================

Notation of the slides: joint variables q in R^n, task i with variables
x_i = f_i(q) in R^{m_i} and Jacobian J_i = d f_i / d q; task error
x~_i = x_{i,d} - x_i (desired minus actual); joint velocity of one task

    q_dot = J_i^# (x_dot_{i,d} + K_i x~_i) + N_i q_dot_0,     N_i = I_n - J_i^# J_i,

with J_i^# = J_i^T (J_i J_i^T)^-1 for a full-row-rank J_i. For tasks a, b, c in
priority order the projector in front of task c is N_a N_b (successive
projections, eq. 3 of the slides) or N_ab = I - J_ab^# J_ab with
J_ab = [J_a; J_b] (augmented projections, eq. 4). With x_dot_d = 0 the error
obeys x~_dot = -M x~ (slides 33-35).

Planar serial chain: revolute joints, link lengths l_i, angles measured from
the x axis (y up); the end of link k is at sum_{i<=k} l_i [cos, sin](sum_{j<=i} q_j).
"""
from __future__ import annotations

import numpy as np

METHODS = ("successive", "augmented")


# ---------------------------------------------------------------- pseudoinverse
def pinv(J, eps: float = 0.0, damping: float = 0.0):
    """Moore-Penrose pseudoinverse J^# by SVD (singular values below 1e-10 count as zero).

    With eps > 0, singular values s < eps are damped with lambda^2 = damping^2 (1 - (s/eps)^2),
    J^# = V diag(s / (s^2 + lambda^2)) U^T: bounded near a singularity, and exactly
    J^T (J J^T)^-1 wherever all the singular values are >= eps."""
    J = np.atleast_2d(np.asarray(J, float))
    U, s, Vt = np.linalg.svd(J, full_matrices=False)
    lam2 = damping ** 2 * np.clip(1.0 - (s / eps) ** 2, 0.0, None) if eps > 0 else np.zeros_like(s)
    keep = (s > 1e-10) | (lam2 > 0)
    inv = np.where(keep, s / np.where(keep, s ** 2 + lam2, 1.0), 0.0)
    return Vt.T @ (inv[:, None] * U.T)


def null_projector(J, Jp=None):
    """N = I_n - J^# J: projects any joint velocity onto the null space of J (J N = 0)."""
    J = np.atleast_2d(np.asarray(J, float))
    Jp = pinv(J) if Jp is None else Jp
    return np.eye(J.shape[1]) - Jp @ J


def rank(M, tol: float = 1e-9) -> int:
    M = np.atleast_2d(np.asarray(M, float))
    return int(np.linalg.matrix_rank(M, tol=tol)) if M.size else 0


# ---------------------------------------------------------------- planar chain
def link_angles(q):
    return np.cumsum(np.asarray(q, float))


def chain_points(q, lengths):
    """Base, joints and end effector of a planar chain: (n+1) x 2."""
    th = link_angles(q)
    steps = np.column_stack([lengths * np.cos(th), lengths * np.sin(th)])
    return np.vstack([np.zeros(2), np.cumsum(steps, axis=0)])


def link_position(q, lengths, upto: int | None = None):
    """Position of the end of link `upto` (the end effector by default), slides 39 and 42."""
    k = len(q) if upto is None else int(upto)
    return chain_points(q, lengths)[k]


def link_jacobian(q, lengths, upto: int | None = None):
    """2 x n Jacobian of link_position: column k is the sum over i >= k (up to `upto`) of
    l_i [-sin, cos](theta_i); the columns after `upto` are null (slide 42)."""
    n = len(q)
    k = n if upto is None else int(upto)
    th = link_angles(q)
    lengths = np.asarray(lengths, float).copy()
    lengths[k:] = 0.0
    cols = np.column_stack([-lengths * np.sin(th), lengths * np.cos(th)])     # per link
    tail = np.cumsum(cols[::-1], axis=0)[::-1]                                # sum over i >= col
    return tail.T


def orientation(q) -> float:
    """End-effector orientation of a planar chain, x_b = sum q_i (slide 40)."""
    return float(np.sum(q))


def orientation_jacobian(n: int):
    return np.ones((1, n))


def wrap(angle):
    """Angle in (-pi, pi]."""
    return (np.asarray(angle, float) + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------------- task priority
def projectors(jacobians, method: str, inverse=pinv):
    """P_i, the matrix in front of J_i^# for each task, in priority order:
    P_1 = I; successive P_i = N_1 N_2 ... N_{i-1}; augmented P_i = N_{1..i-1} of the stacked Jacobian."""
    if method not in METHODS:
        raise KeyError(f"unknown method: {method}")
    n = np.atleast_2d(jacobians[0]).shape[1]
    out, P = [], np.eye(n)
    for i, J in enumerate(jacobians):
        out.append(P)
        if method == "successive":
            J = np.atleast_2d(J)
            P = P @ (np.eye(n) - inverse(J) @ J)
        else:
            stack = np.vstack(jacobians[: i + 1])
            P = np.eye(n) - inverse(stack) @ stack
    return out


def priority_velocity(jacobians, references, method: str, inverse=pinv):
    """q_dot = sum_i P_i J_i^# v_i, with v_i = x_dot_{i,d} + K_i x~_i (eqs. 3 and 4 of the slides).
    Same result as with `projectors`, with each pseudo-inverse computed once."""
    if method not in METHODS:
        raise KeyError(f"unknown method: {method}")
    jacobians = [np.atleast_2d(J) for J in jacobians]
    n = jacobians[0].shape[1]
    qd, P = np.zeros(n), np.eye(n)
    last = len(jacobians) - 1
    for i, (J, v) in enumerate(zip(jacobians, references)):
        Jp = inverse(J)
        qd = qd + P @ (Jp @ np.atleast_1d(v))
        if i == last:
            break
        if method == "successive":
            P = P - (P @ Jp) @ J
        else:
            stack = np.vstack(jacobians[: i + 1])
            P = np.eye(n) - (Jp @ J if i == 0 else inverse(stack) @ stack)
    return qd


def m_matrix(jacobians, gains, method: str, inverse=pinv):
    """M of slide 34: x~_dot = -M x~ for a regulation problem, M = [J_a; J_b; J_c] [J_a^# K_a, P_b J_b^# K_b, P_c J_c^# K_c]."""
    P = projectors(jacobians, method, inverse)
    cols = [Pi @ inverse(np.atleast_2d(J)) @ np.atleast_2d(K) for Pi, J, K in zip(P, jacobians, gains)]
    return np.vstack(jacobians) @ np.hstack(cols)


def blocks(M, sizes):
    """Sub-matrices M_ij of M for tasks of dimensions `sizes` (slide 35)."""
    edges = np.concatenate([[0], np.cumsum(sizes)])
    return [[M[edges[i]:edges[i + 1], edges[j]:edges[j + 1]] for j in range(len(sizes))] for i in range(len(sizes))]


def row_space_angle(Ja, Jb) -> float:
    """Smallest principal angle (degrees) between the row spaces of J_a and J_b (slide 32)."""
    def basis(J):
        U, s, Vt = np.linalg.svd(np.atleast_2d(J), full_matrices=False)
        return Vt[s > 1e-10 * max(s.max(initial=0), 1e-300)].T
    Qa, Qb = basis(Ja), basis(Jb)
    if not Qa.size or not Qb.size:
        return 90.0
    c = np.linalg.svd(Qa.T @ Qb, compute_uv=False).max()
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def relationship(Ja, Jb, tol: float = 1e-9) -> dict:
    """Slide 31: orthogonal (J_a J_b^# = 0), dependent (rho(J_a^T) + rho(J_b^T) > rho([J_a^T J_b^T]))
    or independent. Orthogonal tasks also pass the independency test; they are reported as orthogonal."""
    Ja, Jb = np.atleast_2d(Ja), np.atleast_2d(Jb)
    ra, rb, rab = rank(Ja.T, tol), rank(Jb.T, tol), rank(np.hstack([Ja.T, Jb.T]), tol)
    product = float(np.linalg.norm(Ja @ pinv(Jb)))
    if ra + rb > rab:
        kind = "dependent"
    elif product < tol * max(1.0, np.linalg.norm(Ja) * np.linalg.norm(pinv(Jb))):
        kind = "orthogonal"
    else:
        kind = "independent"
    return {"kind": kind, "ranks": [ra, rb, rab], "angle": row_space_angle(Ja, Jb), "product": product}


def eigenvalues(M):
    """Eigenvalues of M, sorted by real part: [real parts], [imaginary parts]."""
    ev = np.linalg.eigvals(np.asarray(M, float))
    ev = ev[np.lexsort((ev.imag, ev.real))]
    return ev.real, ev.imag


def symmetric_eigenvalues(M):
    """Eigenvalues of (M + M^T) / 2: x~^T M x~ > 0 for every x~ != 0 iff they are all > 0."""
    M = np.asarray(M, float)
    return np.linalg.eigvalsh(0.5 * (M + M.T))


# ---------------------------------------------------------------- closed loop
def clik(q0, tasks, method: str, dt: float, steps: int, inverse=pinv, max_speed: float | None = None):
    """Closed-loop inverse kinematics with tasks in priority order (Euler integration).

    tasks(q) -> (jacobians, references, errors): the Jacobians J_i, the references
    v_i = x_dot_{i,d} + K_i x~_i and the errors x~_i at q. Returns the joint positions
    (steps+1) x n, the errors at each step and the joint velocities (steps x n).
    With max_speed, a joint velocity faster than that is scaled down (all joints together)."""
    q = np.asarray(q0, float).copy()
    Q, E, V = [q.copy()], [], []
    for _ in range(int(steps)):
        Js, refs, errs = tasks(q)
        E.append([np.atleast_1d(e).copy() for e in errs])
        qd = priority_velocity(Js, refs, method, inverse)
        if max_speed is not None:
            peak = np.abs(qd).max()
            if peak > max_speed:
                qd = qd * (max_speed / peak)
        V.append(qd)
        q = q + dt * qd
        Q.append(q.copy())
    _, _, errs = tasks(q)
    E.append([np.atleast_1d(e).copy() for e in errs])
    return np.array(Q), E, np.array(V)

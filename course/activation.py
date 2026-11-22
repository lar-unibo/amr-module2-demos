"""
Task activation (lecture 4, part 4): activation signals and regularized pseudo-inverses.
======================================================================================

Each scalar task i has an activation 0 <= alpha_i <= 1 (slide 46): 1 active,
0 inactive, in between in transition; A = diag(alpha_i) weights the rows of the
least-squares problem min || A (x_dot - J q_dot) ||.

The pseudo-inverses below follow E. Simetti, G. Casalino, "A novel practical
technique to integrate inequality control objectives and task transitions in
priority based control", J. Intell. Robot. Syst. (2016), the reference of
slides 45-47 (equation numbers of the paper):

    weighted        (A X)^# A                                       eq. 27, jumps as alpha_i leaves 0
    SVO             (X^T A A X + V P V^T)^# X^T A A                  sec. 3.1, singular value oriented only
    task oriented   (X^T A X)^# X^T A A                              eq. 31, regularization J^T A (I-A) J
    both            (X^T A X + V P V^T)^# X^T A A                    eq. 45
    X^{#,A,Q}       (X^T A X + eta (I-Q)^T (I-Q) + V P V^T)^# X^T A A   eq. 58

P = diag(p_i): a decreasing bell of the singular values of the matrix it
regularizes (the paper does not give its parameters; the threshold and peak
here are the demo's choice). The priority levels are combined by eq. 59-61,
the last level being the minimization of q_dot.
"""
from __future__ import annotations

import numpy as np

from .redundancy import pinv

THRESHOLD = 0.01        # SVO regularization: singular values below this are regularized (demo's choice)
PEAK = 0.01             # SVO regularization added to a zero singular value (demo's choice)
ETA = 10.0              # weight of the minimization of q_dot (value of the paper, Fig. 4)


# ---------------------------------------------------------------- activation functions
def _cosine_step(t):
    """0 for t <= 0, 1 for t >= 1, (1 - cos(pi t)) / 2 in between (smooth)."""
    t = np.clip(np.asarray(t, float), 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(np.pi * t))


def activation_upper(x, x_max: float, beta: float):
    """Inequality x <= x_M (slide 45): 0 for x <= x_M - beta (satisfied, inactive), 1 for x >= x_M
    (violated, active), a smooth rise across the buffer beta (eq. 66-67 of the paper).
    With beta = 0: an on/off switch at x_M."""
    x = np.asarray(x, float)
    if beta <= 0:
        return (x > x_max).astype(float)
    return _cosine_step((x - (x_max - beta)) / beta)


def activation_lower(x, x_min: float, beta: float):
    """Inequality x >= x_m: 1 for x <= x_m, 0 for x >= x_m + beta."""
    return activation_upper(-np.asarray(x, float), -x_min, beta)


def bell(s, threshold: float = THRESHOLD, peak: float = PEAK):
    """Decreasing bell of a singular value: `peak` at 0, 0 from `threshold` on (cosine in between)."""
    s = np.asarray(s, float)
    if threshold <= 0 or peak <= 0:
        return np.zeros_like(s)
    return peak * (1.0 - _cosine_step(s / threshold))


# ---------------------------------------------------------------- pseudo-inverses
def _sym_inverse(H, threshold: float, peak: float):
    """(H + V P V^T)^# for a symmetric positive semidefinite H = V diag(s) V^T, P = diag(bell(s))."""
    U, s, Vt = np.linalg.svd(0.5 * (H + H.T))
    d = s + bell(s, threshold, peak)
    inv = np.where(d > 1e-12, 1.0 / np.where(d > 1e-12, d, 1.0), 0.0)
    return Vt.T @ (inv[:, None] * U.T)


def weighted_pinv(X, A):
    """(A X)^# A (eq. 27): the minimum-norm solution of min ||A (x_dot - X q_dot)||.
    Invariant to the weights of linearly independent rows: it jumps when alpha_i leaves 0."""
    X, A = np.atleast_2d(X), np.atleast_2d(A)
    return pinv(A @ X) @ A


def svo_pinv(X, A, threshold: float = THRESHOLD, peak: float = PEAK):
    """Weighted problem with the singular value oriented regularization only (paper, sec. 3.1, Fig. 1)."""
    X, A = np.atleast_2d(X), np.atleast_2d(A)
    return _sym_inverse(X.T @ A @ A @ X, threshold, peak) @ X.T @ A @ A


def regularized_pinv(X, A, Q=None, eta: float = ETA, threshold: float = THRESHOLD, peak: float = PEAK):
    """X^{#,A,Q} = (X^T A X + eta (I-Q)^T (I-Q) + V P V^T)^# X^T A A (eq. 58).

    The task-oriented regularization X^T A (I - A) X turns X^T A A X into X^T A X: it acts only
    on the rows in transition. With Q = I the eta term vanishes; with peak = 0 there is no SVO term."""
    X, A = np.atleast_2d(X), np.atleast_2d(A)
    n = X.shape[1]
    H = X.T @ A @ X
    if Q is not None:
        R = np.eye(n) - Q
        H = H + eta * R.T @ R
    return _sym_inverse(H, threshold, peak) @ X.T @ A @ A


def icat(levels, n: int, eta: float = ETA, threshold: float = THRESHOLD, peak: float = PEAK, minimize: bool = True):
    """Priority levels with activations (eq. 59-61 of the paper).

    levels: [(J_k, A_k, x_dot_k)] from the highest priority. With minimize, a last level
    (J = I, A = I, x_dot = 0) minimizes q_dot and consumes the residual arbitrariness."""
    I = np.eye(n)
    rho, Q = np.zeros(n), I.copy()
    stack = list(levels) + ([(I, I, np.zeros(n))] if minimize else [])
    for J, A, xd in stack:
        J, A, xd = np.atleast_2d(J), np.atleast_2d(A), np.atleast_1d(xd)
        JQ = J @ Q
        W = JQ @ regularized_pinv(JQ, A, Q, eta, threshold, peak)
        Pk = regularized_pinv(JQ, A, I, eta, threshold, peak)
        T = I - Q @ Pk @ W @ J
        rho = T @ rho + Q @ Pk @ W @ xd
        Q = Q @ (I - Pk @ JQ)
    return rho


def prioritized_weighted(levels, n: int, inverse=pinv):
    """The same priority levels without regularization: each level is solved by the weighted
    pseudo-inverse in the null space left by the levels above (prioritized least squares)."""
    rho, Q = np.zeros(n), np.eye(n)
    for J, A, xd in levels:
        J, A, xd = np.atleast_2d(J), np.atleast_2d(A), np.atleast_1d(xd)
        AJQ = A @ J @ Q
        P = inverse(AJQ)
        rho = rho + Q @ P @ (A @ (xd - J @ rho))
        Q = Q @ (np.eye(n) - P @ AJQ)
    return rho

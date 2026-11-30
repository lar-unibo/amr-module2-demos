"""
A small dense quadratic-program solver (numpy only).
====================================================

    minimize    1/2 z^T P z + c^T z
    subject to  G z <= h

Primal-dual interior-point method with Mehrotra's predictor-corrector, in the
form of Vandenberghe's CVXOPT notes: residuals r_d = P z + c + G^T lam,
r_p = G z + s - h, complementarity s o lam -> 0 with s, lam > 0. The Newton
system is reduced to (P + G^T W G) dz = ..., W = diag(lam / s). Dense, for the
small problems of the TrajOpt demo (tens to a few hundred variables); P must be
positive semidefinite and P + G^T G positive definite.

The browser runtime of the site has numpy only, so this replaces a QP library.
"""
from __future__ import annotations

import numpy as np


class QPResult(dict):
    """z, s, lam, iterations, converged, objective."""
    __getattr__ = dict.__getitem__


def solve_qp(P, c, G, h, tol: float = 1e-8, max_iter: int = 60) -> QPResult:
    P, c = np.asarray(P, float), np.asarray(c, float)
    G, h = np.atleast_2d(np.asarray(G, float)), np.asarray(h, float)
    n, m = len(c), len(h)
    if m == 0:
        z = np.linalg.solve(P, -c)
        return QPResult(z=z, s=np.zeros(0), lam=np.zeros(0), iterations=0, converged=True,
                        objective=float(0.5 * z @ P @ z + c @ z))
    # start: least squares with unit weights, then shift s and lam inside the cone
    K = P + G.T @ G
    z = np.linalg.solve(K, -c + G.T @ h)
    s = h - G @ z
    alpha = -s.min()
    s = s if alpha < -1e-8 else s + (1 + max(alpha, 0.0))
    lam = np.ones(m)
    scale = max(1.0, np.abs(c).max(initial=0.0), np.abs(h).max(initial=0.0))
    converged = False
    best, best_err = (z, s, lam), np.inf
    it = 0
    for it in range(1, max_iter + 1):
        r_d = P @ z + c + G.T @ lam
        r_p = G @ z + s - h
        mu = s @ lam / m
        err = max(np.linalg.norm(r_d, np.inf), np.linalg.norm(r_p, np.inf), mu) / scale
        if err < best_err:
            best, best_err = (z, s, lam), err
        if err <= tol:
            converged = True
            break
        if mu < 1e-16 * scale:                    # complementarity exhausted: round-off territory
            break
        W = lam / s
        M = P + G.T @ (W[:, None] * G)
        try:
            L = np.linalg.cholesky(M + 1e-12 * (np.trace(M) / n + 1.0) * np.eye(n))
        except np.linalg.LinAlgError:
            L = None

        def newton(r_c):
            # P dz + G^T dl = -r_d ; G dz + ds = -r_p ; lam o ds + s o dl = -r_c
            rhs = -r_d - G.T @ (W * r_p) + G.T @ (r_c / s)
            if L is not None:
                dz = np.linalg.solve(L.T, np.linalg.solve(L, rhs))
            else:
                dz = np.linalg.lstsq(M, rhs, rcond=None)[0]
            dl = W * (G @ dz + r_p) - r_c / s
            ds = -(r_c + s * dl) / lam
            return dz, ds, dl

        def step_to_boundary(v, dv):
            neg = dv < 0
            return min(1.0, float(np.min(-v[neg] / dv[neg]))) if neg.any() else 1.0

        # predictor (affine scaling)
        dz, ds, dl = newton(s * lam)
        a_aff = min(step_to_boundary(s, ds), step_to_boundary(lam, dl))
        mu_aff = (s + a_aff * ds) @ (lam + a_aff * dl) / m
        sigma = (mu_aff / mu) ** 3
        # corrector
        dz, ds, dl = newton(s * lam + ds * dl - sigma * mu)
        a = 0.99 * min(step_to_boundary(s, ds), step_to_boundary(lam, dl))
        z, s, lam = z + a * dz, s + a * ds, lam + a * dl
    z, s, lam = best
    converged = converged or best_err <= 1e3 * tol
    return QPResult(z=z, s=s, lam=lam, iterations=it, converged=converged, residual=float(best_err),
                    objective=float(0.5 * z @ P @ z + c @ z))


def solve_hinge_qp(H, g, A, b, mu: float, s: float, tol: float = 1e-8, max_iter: int = 60) -> QPResult:
    """The convex subproblem of TrajOpt, with its structure:

        minimize    1/2 x^T H x + g^T x + mu sum_i max(a_i^T x + b_i, 0)
        subject to  -s <= x_j <= s          (trust region: a box)

    It is the QP of solve_qp in z = (x, t) with the slacks t_i >= a_i^T x + b_i, t_i >= 0
    (slide 46); the same interior-point iterations, but the slacks are eliminated from
    the Newton system, which becomes n x n (n = len(x)) whatever the number of rows of A.
    An absolute value |y| enters as two rows, max(y, 0) + max(-y, 0)."""
    H, g = np.asarray(H, float), np.asarray(g, float)
    A, b = np.asarray(A, float).reshape(-1, len(g)), np.asarray(b, float)
    n, m = len(g), len(b)
    M = 2 * m + 2 * n
    # feasible start: x = 0, t = max(b, 0) + 1
    x, t = np.zeros(n), np.maximum(b, 0.0) + 1.0

    def G_mul(x, t):
        return np.concatenate([A @ x - t, -t, x, -x])

    hvec = np.concatenate([-b, np.zeros(m), np.full(2 * n, s)])
    sl = hvec - G_mul(x, t)
    i1, i2, i3, i4 = slice(0, m), slice(m, 2 * m), slice(2 * m, 2 * m + n), slice(2 * m + n, M)
    # dual start with zero dual residual: lam_1 = lam_2 = mu / 2 and lam_3 - lam_4 = -(g + A^T lam_1)
    lam = np.empty(M)
    lam[i1] = lam[i2] = 0.5 * mu
    v = g + A.T @ lam[i1]
    lam[i3], lam[i4] = np.maximum(-v, 0.0) + 1.0, np.maximum(v, 0.0) + 1.0
    scale = max(1.0, np.abs(g).max(initial=0.0), mu, np.abs(b).max(initial=0.0), s)
    best, best_err, converged, it = (x, t, sl, lam), np.inf, False, 0

    def GT_mul(l):
        return A.T @ l[i1] + l[i3] - l[i4], -l[i1] - l[i2]

    for it in range(1, max_iter + 1):
        gx, gt = GT_mul(lam)
        r_dx, r_dt = H @ x + g + gx, mu + gt
        r_p = G_mul(x, t) + sl - hvec
        mu_c = sl @ lam / M
        err = max(np.abs(r_dx).max(initial=0.0), np.abs(r_dt).max(initial=0.0), np.abs(r_p).max(), mu_c) / scale
        if err < best_err:
            best, best_err = (x, t, sl, lam), err
        if err <= tol:
            converged = True
            break
        if mu_c < 1e-16 * scale:
            break
        W = lam / sl
        W1, W2, W3, W4 = W[i1], W[i2], W[i3], W[i4]
        D = W1 + W2
        S = H + A.T @ ((W1 * W2 / D)[:, None] * A) + np.diag(W3 + W4)
        try:
            L = np.linalg.cholesky(S + 1e-12 * (np.trace(S) / max(n, 1) + 1.0) * np.eye(n))
        except np.linalg.LinAlgError:
            L = None

        def newton(r_c):
            # right-hand side of (P + G^T W G) dz = -r_d - G^T W r_p + G^T (r_c / s)
            v = W * r_p - r_c / sl
            vx, vt = GT_mul(v)
            rx, rt = -r_dx - vx, -r_dt - vt
            rhs = rx + A.T @ (W1 * rt / D)
            dx = np.linalg.solve(L.T, np.linalg.solve(L, rhs)) if L is not None else np.linalg.lstsq(S, rhs, rcond=None)[0]
            dt = (rt + W1 * (A @ dx)) / D
            dl = W * (G_mul(dx, dt) + r_p) - r_c / sl
            ds = -(r_c + sl * dl) / lam
            return dx, dt, ds, dl

        def to_boundary(v, dv):
            neg = dv < 0
            return min(1.0, float(np.min(-v[neg] / dv[neg]))) if neg.any() else 1.0

        dx, dt, ds, dl = newton(sl * lam)
        a_aff = min(to_boundary(sl, ds), to_boundary(lam, dl))
        sigma = (((sl + a_aff * ds) @ (lam + a_aff * dl) / M) / mu_c) ** 3
        dx, dt, ds, dl = newton(sl * lam + ds * dl - sigma * mu_c)
        a = 0.99 * min(to_boundary(sl, ds), to_boundary(lam, dl))
        x, t, sl, lam = x + a * dx, t + a * dt, sl + a * ds, lam + a * dl
    x, t, sl, lam = best
    converged = converged or best_err <= 1e3 * tol
    objective = 0.5 * x @ H @ x + g @ x + mu * np.maximum(A @ x + b, 0.0).sum()
    return QPResult(z=x, t=t, s=sl, lam=lam, iterations=it, converged=converged, residual=float(best_err),
                    objective=float(objective))

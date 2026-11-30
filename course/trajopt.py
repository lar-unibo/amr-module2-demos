"""
Trajectory optimization: TrajOpt on a planar arm (lecture 5, part 5).
====================================================================

Kinematic case (slides 42-43): the variables are the waypoints q_1..q_K of the
arm (joint angles, unwrapped); q_1 = q_start is fixed. The goal is either a
configuration (q_K = q_goal, fixed) or an end-effector position, the equality
constraint h(q_K) = p(q_K) - p_goal = 0 (slide 43).

    f(q_1:K) = sum_k |q_{k+1} - q_k|^2                                  (slide 42)
    g = d_safe - sd(A_i, O_j) <= 0   for every link i and obstacle j      (slide 48)

Sequential convex optimization with l1 penalties and a trust region (slides
45-46, Schulman et al., RSS 2013, Algorithm 1):

    penalty loop      mu <- k mu until the constraints are satisfied
    convexify loop    linearize sd and h around the current x (slide 49):
                      sd(q) ~ sd(q0) - n^T J_pA(q0) (q - q0)
                      only for the pairs closer than d_check
    trust-region loop solve  min f + mu sum |g~|+ + mu sum |h~|,  |x - x0|_inf <= s
                      true / model improvement > c: accept, s <- tau+ s
                      otherwise reject, s <- tau- s

f is quadratic, so its model is exact. The convex subproblem is a QP with
slack variables (slide 46), solved by course.qp.solve_hinge_qp; an absolute
value |h~| is max(h~, 0) + max(-h~, 0).

Where the constraint is imposed. "waypoints": at q_2..q_K only, as written on
the slides; two consecutive waypoints can then lie on the two sides of a thin
obstacle. "motion" (default): on every segment q = (1 - t) q_k + t q_{k+1}, the
motion is sampled and, for every link and obstacle, the constraint is imposed
at the sample closest to the obstacle; its gradient goes to the two waypoints
with the weights 1 - t and t. The parameter values (mu_0, k, s_0, tau+-, c,
tolerances, samples) are choices of this demo.
"""
from __future__ import annotations

import time

import numpy as np

from .collision import TWO_PI, arm_distances, arm_points, point_jacobian, wrap_diff
from .qp import solve_hinge_qp

PARAMS = {
    "mu0": 10.0, "k": 10.0, "mu_max": 1e4,
    "s0": 0.3, "s_max": 1.0, "tau_plus": 1.5, "tau_minus": 0.3, "c": 0.25,
    "max_convexify": 30, "max_trust": 8, "xtol": 1e-4, "ftol": 1e-4, "ctol": 1e-3,
}
CHECKS = ("motion", "waypoints")


class Problem:
    """A planar arm among obstacles; goal ('joint', q) or ('position', p)."""

    def __init__(self, lengths, radius, obstacles, start, goal, goal_kind: str = "joint", K: int = 20,
                 d_safe: float = 0.05, d_check: float = 0.25, check: str = "motion", samples: int = 10):
        self.lengths, self.radius = np.asarray(lengths, float), float(radius)
        self.obstacles = list(obstacles)
        self.start = np.asarray(start, float)
        self.goal_kind = goal_kind
        self.goal = np.asarray(goal, float)
        self.K, self.n = int(K), len(self.lengths)
        self.d_safe, self.d_check = float(d_safe), float(max(d_check, d_safe + 1e-3))
        self.check, self.samples = check, int(samples)
        self.free_last = goal_kind == "position"
        self.var_index = np.arange(1, self.K if self.free_last else self.K - 1)    # variable waypoints
        self.nv = len(self.var_index) * self.n
        self.slot = {int(k): v for v, k in enumerate(self.var_index)}
        # f = |D Q|^2 with D the (K-1) x K difference matrix, split into variable and fixed waypoints
        D = np.zeros((self.K - 1, self.K))
        D[np.arange(self.K - 1), np.arange(self.K - 1)] = -1.0
        D[np.arange(self.K - 1), np.arange(1, self.K)] = 1.0
        self.D, self.Dv = D, D[:, self.var_index]
        self.H = 2.0 * np.kron(self.Dv.T @ self.Dv, np.eye(self.n))

    # ------------------------------------------------------------ trajectories
    def full(self, x):
        """All the waypoints (K x n) from the variables x."""
        Q = np.zeros((self.K, self.n))
        Q[0] = self.start
        Q[self.var_index] = np.asarray(x, float).reshape(-1, self.n)
        if not self.free_last:
            Q[-1] = self.goal
        return Q

    def variables(self, Q):
        return np.asarray(Q, float)[self.var_index].ravel()

    def cost(self, Q) -> float:
        d = np.diff(np.asarray(Q, float), axis=0)
        return float(np.sum(d * d))

    # ------------------------------------------------------------ constraints
    def collisions(self, Q):
        """sd, p_A, p_B, n for every configuration of Q (len(Q) x n_links x M)."""
        return arm_distances(Q, self.lengths, self.radius, self.obstacles)

    def checked(self, Q) -> dict:
        """The constrained points: one per segment (or waypoint), link and obstacle.

        Returns arrays over the points: k (segment / waypoint), t (position on the segment),
        link, obstacle, sd, p_A, p_B, n, q (the configuration)."""
        Q = np.asarray(Q, float)
        M, n = len(self.obstacles), self.n
        if self.check == "waypoints":
            k = np.arange(1, self.K)
            C = Q[1:, None]                                              # (K-1) x 1 x n
            t = np.zeros(1)
        else:
            k = np.arange(self.K - 1)
            t = np.arange(self.samples + 1) / self.samples
            C = Q[:-1, None] * (1 - t[None, :, None]) + Q[1:, None] * t[None, :, None]   # (K-1) x S x n
        S = C.shape[1]
        sd, pa, pb, nn = self.collisions(C.reshape(-1, n))
        sd = sd.reshape(len(k), S, n, M)
        best = np.argmin(sd, axis=1)                                     # (K-1) x n x M
        seg, link, obs = np.meshgrid(np.arange(len(k)), np.arange(n), np.arange(M), indexing="ij")
        flat = (seg * S + best) * 1                                      # index of the configuration in C
        def pick(a):
            return a.reshape(len(k) * S, n, M, *a.shape[3:])[flat, link, obs]
        out = {"k": np.broadcast_to(k[:, None, None], seg.shape), "t": t[best], "link": link, "obstacle": obs,
               "sd": pick(sd.reshape(-1, n, M)), "pa": pick(pa), "pb": pick(pb), "n": pick(nn),
               "q": C.reshape(-1, n)[flat]}
        return {key: np.asarray(v).reshape(-1, *np.asarray(v).shape[3:]) for key, v in out.items()}

    def h_value(self, Q):
        if not self.free_last:
            return np.zeros(0)
        return arm_points(Q[-1], self.lengths)[-1] - self.goal

    def violations(self, Q):
        """(sum of |g|+ over the constrained points, sum |h|, max violation)."""
        g = np.maximum(self.d_safe - self.checked(Q)["sd"], 0.0) if self.obstacles else np.zeros(0)
        h = np.abs(self.h_value(Q))
        return float(g.sum()), float(h.sum()), float(max(g.max(initial=0.0), h.max(initial=0.0)))

    def merit(self, Q, mu) -> float:
        g, h, _ = self.violations(Q)
        return self.cost(Q) + mu * (g + h)

    # ------------------------------------------------------------ convexification
    def convexify(self, x):
        """Linear models of the collision constraints closer than d_check, and of h (slide 49):

            g~ = d_safe - sd(q0) + n^T J_pA(q0) (q - q0)."""
        Q = self.full(x)
        A_rows, b, active = np.zeros((0, self.nv)), np.zeros(0), {}
        if self.obstacles:
            c = self.checked(Q)
            on = c["sd"] < self.d_check
            active = {key: v[on] for key, v in c.items()}
            a = int(on.sum())
            if a:
                origins = arm_points(active["q"], self.lengths)[:, :-1]           # a x n x 2
                rel = active["pa"][:, None, :] - origins
                nrm = active["n"]
                grad_q = nrm[:, None, 0] * -rel[..., 1] + nrm[:, None, 1] * rel[..., 0]   # n^T (z x (p_A - o_j))
                grad_q = np.where(np.arange(self.n)[None, :] <= active["link"][:, None], grad_q, 0.0)
                A_rows = np.zeros((a, self.nv))
                for r in range(a):
                    kk, tt = int(active["k"][r]), float(active["t"][r])
                    for wp, w in ((kk, 1.0 - tt), (kk + 1, tt)):
                        v = self.slot.get(wp)
                        if v is not None and w > 0:
                            A_rows[r, v * self.n:(v + 1) * self.n] += w * grad_q[r]
                b = self.d_safe - active["sd"]
        Jh, h0 = np.zeros((0, self.nv)), np.zeros(0)
        if self.free_last:
            h0 = self.h_value(Q)
            Jh = np.zeros((len(h0), self.nv))
            Jh[:, -self.n:] = point_jacobian(Q[-1], self.lengths, self.n - 1, arm_points(Q[-1], self.lengths)[-1])
        return {"A": A_rows, "b": b, "active": active, "Jh": Jh, "h0": h0}

    def model_merit(self, x0, dx, model, mu) -> float:
        g = np.maximum(model["b"] + model["A"] @ dx, 0.0).sum()
        h = np.abs(model["h0"] + model["Jh"] @ dx).sum()
        return self.cost(self.full(x0 + dx)) + mu * (g + h)

    def solve_subproblem(self, x0, model, mu, s):
        """The convex subproblem in dx = x - x0: f exact (quadratic), linear models in the
        hinge terms, |dx|_inf <= s."""
        grad_f = self.H @ x0 + self._linear_term()
        A = np.vstack([model["A"], model["Jh"], -model["Jh"]])
        b = np.concatenate([model["b"], model["h0"], -model["h0"]])
        result = solve_hinge_qp(self.H, grad_f, A, b, mu, s)
        return result.z, result

    def _linear_term(self):
        """Linear part of f in x: 2 Dv^T D Q_fixed, with the fixed waypoints only."""
        fixed = np.zeros((self.K, self.n))
        fixed[0] = self.start
        if not self.free_last:
            fixed[-1] = self.goal
        return 2.0 * (self.Dv.T @ (self.D @ fixed)).ravel()


# ---------------------------------------------------------------- the algorithm
def optimize(problem: Problem, Q_init, params: dict | None = None) -> dict:
    """Run TrajOpt from the initial waypoints; returns the result and one record per
    trust-region iteration (for the playback of the demo)."""
    p = {**PARAMS, **(params or {})}
    t0 = time.perf_counter()
    x = problem.variables(Q_init)
    mu, s = p["mu0"], p["s0"]
    history = [_record(problem, x, mu, s, event="initialization")]
    qps = 0
    status = "penalty limit"
    for penalty in range(1, 100):
        for convexify in range(1, p["max_convexify"] + 1):
            model = problem.convexify(x)
            merit_x = problem.merit(problem.full(x), mu)
            done = False
            for trust in range(1, p["max_trust"] + 1):
                dx, qp = problem.solve_subproblem(x, model, mu, s)
                qps += 1
                model_improve = merit_x - problem.model_merit(x, dx, model, mu)
                true_improve = merit_x - problem.merit(problem.full(x + dx), mu)
                ratio = true_improve / model_improve if model_improve > 1e-12 else 0.0
                accept = model_improve > 1e-12 and ratio > p["c"]
                used = s
                if accept:
                    x = x + dx
                    s = min(p["tau_plus"] * s, p["s_max"])
                else:
                    s = p["tau_minus"] * s
                history.append(_record(problem, x, mu, s, penalty=penalty, convexify=convexify, trust=trust,
                                       s_used=used, model_improve=model_improve, true_improve=true_improve,
                                       ratio=ratio, accepted=accept, active=len(model["b"]),
                                       qp_iterations=qp.iterations, event="accept" if accept else "reject"))
                if model_improve < 0.1 * p["ftol"] or s < p["xtol"]:
                    done = True                       # converged: no model improvement left
                    break
                if accept:
                    done = true_improve < p["ftol"]
                    break
            if done:
                break
        g, h, worst = problem.violations(problem.full(x))
        if worst <= p["ctol"]:
            status = "feasible"
            history[-1]["event"] += ", constraints satisfied"
            break
        if mu * p["k"] > p["mu_max"]:
            status = "infeasible"
            history[-1]["event"] += ", penalty limit reached"
            break
        mu *= p["k"]
        s = max(s, p["s0"])
        history[-1]["event"] += f", constraints violated: mu <- {mu:g}"
    Q = problem.full(x)
    return {"Q": Q, "status": status, "feasible": status == "feasible", "cost": problem.cost(Q),
            "history": history, "qps": qps, "ms": 1000 * (time.perf_counter() - t0)}


def _record(problem, x, mu, s, **extra):
    Q = problem.full(x)
    g, h, worst = problem.violations(Q)
    return {"Q": Q, "mu": mu, "s": s, "cost": problem.cost(Q), "violation": g + h, "max_violation": worst,
            "merit": problem.cost(Q) + mu * (g + h), **extra}


# ---------------------------------------------------------------- initializations
def straight_line(start, end, K: int):
    """K waypoints on the straight line from start to end (joint space, unwrapped)."""
    t = np.linspace(0.0, 1.0, K)[:, None]
    return np.asarray(start, float) + t * (np.asarray(end, float) - np.asarray(start, float))


def straight_ends(start, goal):
    """The four straight lines of the torus between two configurations of a 2R arm: each
    joint turns the short way or the long way round. The short one first."""
    d = wrap_diff(start, goal)
    out = []
    for a in (0, 1):
        for b in (0, 1):
            alt = d.copy()
            if a:
                alt[0] -= np.sign(d[0] or 1.0) * TWO_PI
            if b:
                alt[1] -= np.sign(d[1] or 1.0) * TWO_PI
            out.append(np.asarray(start, float) + alt)
    return out


def ik_2r(p, lengths):
    """Both solutions of the 2R inverse kinematics (q2 > 0 first), or [] out of reach."""
    l1, l2 = lengths
    r2 = float(p[0] ** 2 + p[1] ** 2)
    c2 = (r2 - l1 * l1 - l2 * l2) / (2 * l1 * l2)
    if abs(c2) > 1:
        return []
    out = []
    for sgn in (1.0, -1.0):
        q2 = sgn * np.arccos(c2)
        q1 = np.arctan2(p[1], p[0]) - np.arctan2(l2 * np.sin(q2), l1 + l2 * np.cos(q2))
        out.append(np.array([q1, q2]))
    return out


def resample(Q, K: int):
    """K waypoints equally spaced along a polyline in joint space (e.g. an RRT path)."""
    Q = np.asarray(Q, float)
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-12:
        return np.repeat(Q[:1], K, axis=0)
    t = np.linspace(0.0, s[-1], K)
    return np.column_stack([np.interp(t, s, Q[:, i]) for i in range(Q.shape[1])])


def path_clearance(problem: Problem, Q, per_segment: int = 24) -> float:
    """Smallest signed distance along the straight segments between the waypoints, sampled
    more finely than the optimizer does."""
    if not problem.obstacles:
        return float("inf")
    Q = np.asarray(Q, float)
    t = np.linspace(0, 1, per_segment + 1)[:-1]
    fine = np.vstack([Q[i] + t[:, None] * (Q[i + 1] - Q[i]) for i in range(len(Q) - 1)] + [Q[-1:]])
    return float(problem.collisions(fine)[0].min())

"""Lecture 5: the computations against first principles, and the demo sessions behave as their lessons
say (every number quoted in a lesson is checked here)."""
from __future__ import annotations

import json
import unittest

import numpy as np

from course.collision import (arm_distances, box, cell_of, components, cspace_grid, disc, link_spheres, point_jacobian,
                              polygon, segment_polygon, segment_segment, shape_spheres, sphere_distance, sphere_grid)
from course.qp import solve_hinge_qp, solve_qp
from course.sampling import RRT, PlaneSpace, Roadmap, explored_fraction, sample_free
from sessions import runtime
from sessions.planning_common import LENGTHS, RADIUS, SLIDE14, SLIDE14_GOAL, SLIDE14_START, plane_obstacles


def start(demo, **options):
    token = json.loads(runtime.start(demo, json.dumps(options)))["session"]

    def call(action, **payload):
        reply = json.loads(runtime.call(token, action, json.dumps(payload)))
        assert "error" not in reply, reply
        return reply
    return call


# ---------------------------------------------------------------- geometry
class SignedDistance(unittest.TestCase):

    def test_segment_segment(self):
        d, p, q = segment_segment([0, 0], [2, 0], [1, 1], [1, 3])
        self.assertAlmostEqual(float(d), 1.0)
        np.testing.assert_allclose(p, [1, 0]); np.testing.assert_allclose(q, [1, 1])
        self.assertAlmostEqual(float(segment_segment([0, 0], [2, 2], [0, 2], [2, 0])[0]), 0.0)   # crossing
        self.assertAlmostEqual(float(segment_segment([0, 0], [0, 0], [1, -1], [1, 1])[0]), 1.0)  # a point

    def test_polygon_against_brute_force(self):
        """sd = distance - penetration (slide 47): outside, the distance between sampled shapes; inside, the
        smallest translation that separates them, found by bisection along many directions."""
        V = polygon([[0, 0], [2, 0.3], [0.8, 1.5]])["points"]
        E0, E1 = V, np.roll(V, -1, axis=0)
        normals = np.stack([(E1 - E0)[:, 1], -(E1 - E0)[:, 0]], axis=-1)
        inside = lambda P: np.all(((P[:, None] - E0[None]) * normals[None]).sum(-1) <= 0, axis=1)
        rng = np.random.default_rng(1)
        for _ in range(12):
            P0 = rng.uniform(-1, 3, 2)
            P1 = P0 + rng.normal(0, 1, 2)
            sd = float(segment_polygon(P0[None], P1[None], V)[0][0])
            S = P0 + np.linspace(0, 1, 300)[:, None] * (P1 - P0)
            gap = lambda S: float(segment_segment(S[:, None], S[:, None], E0[None], E1[None])[0].min())
            if not inside(S).any() and gap(S) > 1e-9:
                self.assertAlmostEqual(sd, gap(S), places=4)
                continue
            best = np.inf
            for a in np.linspace(0, 2 * np.pi, 360, endpoint=False):
                u = np.array([np.cos(a), np.sin(a)])
                lo, hi = 0.0, 5.0
                for _ in range(30):
                    m = (lo + hi) / 2
                    if inside(S + m * u).any() or gap(S + m * u) < 1e-9:
                        lo = m
                    else:
                        hi = m
                best = min(best, hi)
            self.assertAlmostEqual(sd, -best, delta=2e-3)

    def test_witness_points_and_gradient(self):
        """p_B - p_A = sd n, and d sd / dq = -n^T J_pA (slide 49), outside and in penetration."""
        shapes = [box([0.25, 1.45], 0.38, 0.13, 0.2), polygon([[1.05, -0.55], [1.55, -0.2], [1.5, -0.85]]),
                  disc([-0.6, -0.45], 0.15)]
        rng = np.random.default_rng(3)
        seen = {True: 0, False: 0}
        for trial in range(1500):
            q = rng.uniform(0, 2 * np.pi, 2)
            o = shapes[trial % 3]
            sd, pa, pb, n = (a[0, :, 0] for a in arm_distances(q[None], LENGTHS, RADIUS, [o]))
            i = int(np.argmin(sd))
            if sd[i] > 0.4:
                continue
            seen[bool(sd[i] < 0)] += 1
            np.testing.assert_allclose(pb[i] - pa[i], sd[i] * n[i], atol=1e-12)
            grad = -(n[i] @ point_jacobian(q, LENGTHS, i, pa[i]))
            e = 1e-6
            fd = [(arm_distances((q + e * d)[None], LENGTHS, RADIUS, [o])[0][0, i, 0]
                   - arm_distances((q - e * d)[None], LENGTHS, RADIUS, [o])[0][0, i, 0]) / (2 * e) for d in np.eye(2)]
            np.testing.assert_allclose(grad, fd, atol=1e-6)
        self.assertGreater(seen[True], 50)
        self.assertGreater(seen[False], 100)


class CSpace(unittest.TestCase):

    def test_slide_14_three_components_with_wrap_around(self):
        mask, _ = cspace_grid(LENGTHS, RADIUS, SLIDE14, 96)
        self.assertEqual(components(mask == 0)[1], 3)
        self.assertGreater(components(mask == 0, wrap=(False, False))[1], 3)    # the torus joins pieces

    def test_grid_matches_direct_checks(self):
        mask, sd = cspace_grid(LENGTHS, RADIUS, SLIDE14, 32)
        th = (np.arange(32) + 0.5) * 2 * np.pi / 32
        for j in (3, 17, 28):
            for i in (0, 11, 25):
                d = arm_distances(np.array([[th[i], th[j]]]), LENGTHS, RADIUS, SLIDE14)[0].min()
                self.assertAlmostEqual(sd[j, i], d)
                self.assertEqual(mask[j, i] > 0, d <= 0)


class Spheres(unittest.TestCase):

    def test_conservative(self):
        """The discs cover the shapes: the sphere distance never exceeds a positive exact distance, and every
        exact collision is a sphere collision (slide 16)."""
        rng = np.random.default_rng(0)
        for _ in range(300):
            q = rng.uniform(0, 2 * np.pi, 2)
            k, side = int(rng.integers(1, 9)), int(rng.integers(1, 6))
            exact = arm_distances(q[None], LENGTHS, RADIUS, SLIDE14)[0].min()
            r, R, _ = link_spheres(q, LENGTHS, RADIUS, k)
            parts = [shape_spheres(o, side) for o in SLIDE14]
            d = sphere_distance(r, R, np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))[0]
            if exact >= 0:
                self.assertLessEqual(d, exact + 1e-9)
            else:
                self.assertLessEqual(d, 0.0)
        exact, _ = cspace_grid(LENGTHS, RADIUS, SLIDE14, 48)
        for k in (1, 3, 8):
            self.assertTrue(np.all(sphere_grid(LENGTHS, RADIUS, SLIDE14, k, 3, 48)[0][exact > 0]))


# ---------------------------------------------------------------- QP
class QuadraticPrograms(unittest.TestCase):

    def test_kkt_conditions(self):
        rng = np.random.default_rng(0)
        for t in range(60):
            n, m = int(rng.integers(2, 30)), int(rng.integers(1, 60))
            A = rng.normal(size=(n, n))
            P = A @ A.T * rng.uniform(0, 1) if t % 3 else np.zeros((n, n))
            c = rng.normal(size=n)
            z0 = rng.normal(size=n)
            G = np.vstack([rng.normal(size=(m, n)), np.eye(n), -np.eye(n)])
            h = np.concatenate([G[:m] @ z0 + rng.uniform(0, 1, m), z0 + 3, -(z0 - 3)])
            r = solve_qp(P, c, G, h)
            self.assertTrue(r.converged)
            scale = max(1.0, np.abs(c).max(), np.abs(h).max())
            self.assertLess(np.abs(P @ r.z + c + G.T @ r.lam).max() / scale, 1e-6)
            self.assertLess(max(0.0, (G @ r.z - h).max()) / scale, 1e-6)
            self.assertGreaterEqual(r.lam.min(), -1e-9)

    def test_hinge_qp_equals_the_slack_formulation(self):
        rng = np.random.default_rng(1)
        for _ in range(40):
            n, m = int(rng.integers(2, 25)), int(rng.integers(0, 50))
            B = rng.normal(size=(n, n))
            H = B @ B.T + np.eye(n) * 0.1
            g, A, b = rng.normal(size=n) * 3, rng.normal(size=(m, n)), rng.normal(size=m)
            mu, s = 10 ** rng.uniform(-1, 1.5), rng.uniform(0.05, 2)
            x = solve_hinge_qp(H, g, A, b, mu, s).z
            P = np.zeros((n + m, n + m)); P[:n, :n] = H
            G = np.vstack([np.hstack([A, -np.eye(m)]), np.hstack([np.zeros((m, n)), -np.eye(m)]),
                           np.hstack([np.eye(n), np.zeros((n, m))]), np.hstack([-np.eye(n), np.zeros((n, m))])])
            ref = solve_qp(P, np.concatenate([g, np.full(m, mu)]), G, np.concatenate([-b, np.zeros(m), np.full(2 * n, s)])).z[:n]
            f = lambda x: 0.5 * x @ H @ x + g @ x + mu * np.maximum(A @ x + b, 0).sum()
            self.assertLessEqual(np.abs(x).max(), s + 1e-7)
            self.assertAlmostEqual(f(x), f(ref), delta=1e-5 * max(1.0, abs(f(ref))))


# ---------------------------------------------------------------- sampling
class SamplingPlanners(unittest.TestCase):

    def test_rrt_tree_is_valid(self):
        sp = PlaneSpace([0, 10, 0, 10], plane_obstacles("forest"))
        r = RRT(sp, [0.8, 0.8], [9.2, 9.2], 0.4, seed=5).run(3000)
        t = r.trees[0]
        X, par = t.X[:t.n], t.parent[:t.n]
        self.assertTrue(np.all(sp.free_motions(X[par[1:]], X[1:])))
        self.assertTrue(np.all(np.linalg.norm(X[1:] - X[par[1:]], axis=1) <= 0.4 + 1e-12))
        self.assertIsNotNone(r.solution)

    def test_prm_roadmap_is_undirected_and_free(self):
        sp = PlaneSpace([0, 10, 0, 10], plane_obstacles("polygons"))
        R = Roadmap(sp, sample_free(sp, 80, "uniform", np.random.default_rng(2), 0.5), 4)
        for i, nbrs in enumerate(R.adjacent):
            for j in nbrs:
                self.assertIn(i, R.adjacent[j])
        E = np.array(R.edges)
        self.assertTrue(np.all(sp.free_motions(R.X[E[:, 0]], R.X[E[:, 1]])))
        q = R.query([0.6, 0.6], [8.5, 6.5])
        self.assertTrue(np.all(sp.free_motions(q["path"][:-1], q["path"][1:])))


# ---------------------------------------------------------------- sessions
class CSpaceDemo(unittest.TestCase):

    def test_presets(self):
        call = start("cspace")
        S = call("preset", name="slide14")
        self.assertEqual(S["grid"]["components"], 3)
        self.assertTrue(S["connected"])
        P = np.array(S["path"])
        self.assertTrue(np.any(np.abs(np.diff(P[:, 0])) > np.pi))      # the path crosses theta_1 = 0
        S = call("preset", name="disconnected")
        self.assertEqual(S["grid"]["components"], 3)
        self.assertNotEqual(S["start_component"], S["goal_component"])
        self.assertFalse(S["connected"])
        S = call("preset", name="limits")
        self.assertEqual(S["grid"]["components"], 4)
        self.assertFalse(S["connected"])

    def test_b_away_from_the_base_is_an_island(self):
        """B near the base is a vertical band of the C-space (all theta_2); moved away it is not."""
        near, _ = cspace_grid(LENGTHS, RADIUS, SLIDE14, 64)
        self.assertTrue(np.any(np.all(near & 2, axis=0)))
        call = start("cspace")
        S = call("move_obstacle", index=1, x=-1.55, y=-0.2)
        self.assertTrue(S["connected"])
        from course.collision import moved
        far, _ = cspace_grid(LENGTHS, RADIUS, [SLIDE14[0], moved(SLIDE14[1], [-1.55, -0.2]), SLIDE14[2]], 64)
        self.assertFalse(np.any(np.all(far & 2, axis=0)))


class SpheresDemo(unittest.TestCase):

    def test_lesson_numbers(self):
        call = start("collision-spheres")
        S = call("preset", name="slide16")                  # forearm 0.12 from A; k = 3 reports a contact
        self.assertAlmostEqual(S["exact"], 0.12, delta=0.005)
        self.assertLess(S["spheres"], 0)
        S = call("preset", name="fine")                     # k = 8: positive again, below the exact one
        self.assertGreater(S["spheres"], 0)
        self.assertLess(S["spheres"], S["exact"])
        S = call("preset", name="one")                      # one disc per link: r + l1/2 = 0.55
        self.assertAlmostEqual(max(S["robot_spheres"]["radii"]), 0.55)
        self.assertTrue(0.6 < S["sphere_fraction"] < 0.72)  # two thirds of C
        self.assertTrue(S["endpoints_rejected"][0])         # the free start is rejected
        self.assertGreater(S["exact"], 0)
        for name in ("one", "slide16", "fine", "contact"):
            self.assertEqual(call("preset", name=name)["missed"], 0)


class RRTDemo(unittest.TestCase):

    def grow(self, call):
        S = call("grow", n=1)
        while not S["done"]:
            S = call("grow", n=5)
        return S

    def test_slide_25(self):
        call = start("rrt")
        call("preset", name="random-node")
        S = self.grow(call)
        self.assertEqual(S["nodes"], 2000)
        self.assertTrue(0.10 < S["explored"] < 0.17)        # about 13 %
        call("preset", name="uniform")
        self.assertGreater(self.grow(call)["explored"], 0.95)

    def test_bidirectional_and_presets(self):
        call = start("rrt")
        call("preset", name="forest")
        self.assertEqual(self.grow(call)["iterations"], 183)
        call("preset", name="bidirectional")
        S = self.grow(call)
        self.assertEqual(S["iterations"], 15)
        np.testing.assert_allclose(S["path"][-1], [9.2, 9.2])  # the goal is reached exactly
        call("preset", name="arm")
        self.assertTrue(self.grow(call)["solved"])

    def test_endpoint_in_collision_stops_the_growth(self):
        call = start("rrt")
        call("preset", name="forest")
        S = call("set_endpoint", which="start", q=[3.0, 2.6])        # inside the box
        self.assertTrue(S["done"])
        self.assertIn("start is in collision", S["blocked"])
        self.assertEqual(call("grow", n=5)["iterations"], 0)
        self.assertIsNone(call("set_endpoint", which="start", q=[0.8, 0.8])["blocked"])

    def test_medians_over_seeds(self):
        sp = PlaneSpace([0, 10, 0, 10], plane_obstacles("forest"))
        single = [RRT(sp, [0.8, 0.8], [9.2, 9.2], 0.4, seed=s).run(20000).iterations for s in range(20)]
        double = [RRT(sp, [0.8, 0.8], [9.2, 9.2], 0.4, bidirectional=True, seed=s).run(20000).iterations for s in range(20)]
        self.assertEqual(np.median(single), 235)
        self.assertEqual(np.median(double), 31)

    def test_goal_bias_in_the_bug_trap(self):
        sp = PlaneSpace([0, 10, 0, 10], plane_obstacles("bugtrap"))
        med = {b: np.median([RRT(sp, [3.2, 5.5], [8.5, 5.5], 0.3, goal_bias=b, seed=s).run(20000).iterations
                             for s in range(15)]) for b in (0.0, 0.05, 0.5)}
        self.assertLess(med[0.05], med[0.0])
        self.assertGreater(med[0.5], 1.8 * med[0.05])        # about twice as many


class PRMDemo(unittest.TestCase):

    def test_presets(self):
        call = start("prm")
        S = call("preset", name="slides")
        self.assertEqual((len(S["nodes"]), S["k"]), (40, 3))
        self.assertGreater(S["degree"][2], 3)               # a node with more than k edges
        self.assertIsNotNone(S["query"]["path"])
        self.assertFalse(S["query"]["direct"])
        S = call("query", which="goal", q=[8.0, 4.0])       # a new query on the same roadmap
        self.assertEqual(S["queries"], 2)
        self.assertIsNone(call("preset", name="passage")["query"]["path"])
        self.assertIsNotNone(call("preset", name="near")["query"]["path"])
        S = call("preset", name="arm")
        self.assertEqual(len(S["nodes"]), 150)

    def test_narrow_passage_counts(self):
        sp = PlaneSpace([0, 10, 0, 10], plane_obstacles("passage"))

        def solved(sampler, n, seed):
            X = sample_free(sp, n, sampler, np.random.default_rng(seed), 0.5)
            return Roadmap(sp, X, 6).query([1.5, 1.5], [8.5, 8.5])["path"] is not None
        self.assertEqual(sum(solved("uniform", 100, s) for s in range(20)), 3)
        self.assertEqual(sum(solved("near", 100, s) for s in range(20)), 15)
        self.assertFalse(solved("halton", 100, 0))
        self.assertTrue(solved("halton", 200, 0))



class TrajOptDemo(unittest.TestCase):

    def test_presets(self):
        call = start("trajopt")
        S = call("preset", name="easy")
        self.assertTrue(S["feasible"])
        self.assertLess(S["init_clearance"], 0)                     # the straight line collides
        self.assertGreater(S["clearance"], S["d_safe"] - 0.005)     # the result keeps the margin
        local = call("preset", name="local")
        self.assertFalse(local["feasible"])
        multi = call("preset", name="multi")
        self.assertTrue(multi["feasible"])
        self.assertFalse(multi["table"][0]["feasible"])
        rrt = call("preset", name="rrt")
        self.assertTrue(rrt["feasible"])
        self.assertLess(rrt["cost"], multi["cost"])                 # the lowest cost
        S = call("preset", name="position")
        self.assertTrue(S["feasible"])
        self.assertLess(S["ee_error"], 1e-3)

    def test_end_effector_goal_two_elbows(self):
        """Both straight lines to the two inverse kinematics solutions reach the target, each with its own elbow."""
        call = start("trajopt")
        call("preset", name="position")
        S = call("initialize", init="multi")
        self.assertIn("θ₂ > 0", S["table"][0]["init"])
        ends = []
        for init in ("straight", "long1"):
            R = call("initialize", init=init)
            self.assertTrue(R["feasible"])
            self.assertLess(R["ee_error"], 1e-3)
            ends.append(np.sin(R["records"][-1]["Q"][-1][1]))
        self.assertGreater(ends[0], 0)
        self.assertLess(ends[1], 0)

    def test_waypoints_only_can_pass_through_an_obstacle(self):
        call = start("trajopt")
        call("preset", name="easy")
        S = call("set", check="waypoints", K=8)
        self.assertTrue(S["feasible"])
        self.assertLess(S["clearance"], 0)
        S = call("set", check="motion")
        self.assertTrue(S["feasible"])
        self.assertGreater(S["clearance"], S["d_safe"] - 0.005)

    def test_accepted_steps_lower_the_merit(self):
        call = start("trajopt")
        S = call("preset", name="easy")
        R = S["records"]
        for prev, rec in zip(R, R[1:]):
            if rec["accepted"] and rec["mu"] == prev["mu"]:
                self.assertLess(rec["merit"], prev["merit"] + 1e-9)


if __name__ == "__main__":
    unittest.main()

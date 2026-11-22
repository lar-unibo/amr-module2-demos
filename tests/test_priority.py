"""Lecture 4: planar chains, pseudoinverse and null projector, successive and augmented projections,
task relationships and the matrix M, activation signals and regularized pseudo-inverses."""
from __future__ import annotations

import unittest

import numpy as np

from course.activation import (activation_lower, activation_upper, bell, icat, prioritized_weighted,
                               regularized_pinv, svo_pinv, weighted_pinv)
from course.redundancy import (chain_points, eigenvalues, link_jacobian, link_position, m_matrix, null_projector,
                               orientation, orientation_jacobian, pinv, priority_velocity, projectors, rank,
                               relationship, row_space_angle, symmetric_eigenvalues)

RNG = np.random.default_rng(4)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def scalar_tasks(ab_deg, c_azimuth_deg, c_elevation_deg):
    """Three unit rows in R^3: a = e_x, b in the xy plane at ab_deg from a, c at an elevation above it."""
    t, g, e = np.radians([ab_deg, c_azimuth_deg, c_elevation_deg])
    a = np.array([[1.0, 0.0, 0.0]])
    b = np.array([[np.cos(t), np.sin(t), 0.0]])
    c = np.array([[np.cos(g) * np.cos(e), np.sin(g) * np.cos(e), np.sin(e)]])
    return a, b, c


class PlanarChain(unittest.TestCase):

    def test_jacobians_match_finite_differences(self):
        lengths = RNG.uniform(0.2, 1.0, 6)
        q = RNG.uniform(-1.5, 1.5, 6)
        for upto in (None, 3, 1):
            J = link_jacobian(q, lengths, upto)
            h = 1e-6
            numeric = np.column_stack([(link_position(q + h * e, lengths, upto) - link_position(q - h * e, lengths, upto)) / (2 * h)
                                       for e in np.eye(6)])
            np.testing.assert_allclose(J, numeric, atol=1e-8)
            if upto is not None:
                np.testing.assert_allclose(J[:, upto:], 0.0)              # slide 42: the last n - m columns are null
        np.testing.assert_allclose(orientation_jacobian(6) @ np.ones(6), orientation(np.ones(6)))

    def test_chain_points(self):
        P = chain_points([np.pi / 2, -np.pi / 2], np.array([1.0, 2.0]))
        np.testing.assert_allclose(P, [[0, 0], [0, 1], [2, 1]], atol=1e-12)

    def test_position_jacobian_is_singular_only_when_aligned(self):
        lengths = np.ones(5)
        self.assertEqual(rank(link_jacobian(np.zeros(5), lengths)), 1)        # all aligned (slide 40)
        self.assertEqual(rank(link_jacobian([0.3, 0, 0, 0, 0], lengths)), 1)  # the first angle only rotates
        self.assertEqual(rank(link_jacobian([0.3, 0.2, 0, 0, 0], lengths)), 2)


class PseudoinverseAndProjector(unittest.TestCase):

    def test_closed_form_and_null_space(self):
        J = RNG.normal(size=(2, 5))
        Jp = pinv(J)
        np.testing.assert_allclose(Jp, J.T @ np.linalg.inv(J @ J.T), atol=1e-12)     # slide 23
        N = null_projector(J)
        np.testing.assert_allclose(J @ N, 0.0, atol=1e-12)                             # slide 25
        np.testing.assert_allclose(N @ N, N, atol=1e-12)                               # idempotent
        np.testing.assert_allclose(N, N.T, atol=1e-12)                                 # symmetric
        self.assertEqual(rank(N), 3)                                                   # dim N(J) = n - m

    def test_minimum_norm(self):
        J = RNG.normal(size=(2, 4))
        xd = RNG.normal(size=2)
        qd = pinv(J) @ xd
        other = qd + null_projector(J) @ RNG.normal(size=4)
        np.testing.assert_allclose(J @ other, xd, atol=1e-12)                          # same task velocity
        self.assertLess(np.linalg.norm(qd), np.linalg.norm(other))

    def test_damping_acts_only_near_a_singularity(self):
        J = np.diag([1.0, 0.02])
        np.testing.assert_allclose(pinv(J, eps=0.01, damping=0.05), np.diag([1.0, 50.0]))
        damped = pinv(J, eps=0.1, damping=0.05)
        self.assertAlmostEqual(damped[0, 0], 1.0)
        self.assertLess(damped[1, 1], 15.0)
        np.testing.assert_allclose(pinv(np.zeros((1, 3))), 0.0)


class Projections(unittest.TestCase):

    def test_first_block_row_and_augmented_triangle(self):
        """Slides 34-37: M_12 = M_13 = 0 for both methods, M_23 = 0 for augmented projections."""
        Js = [RNG.normal(size=(2, 7)), RNG.normal(size=(1, 7)), RNG.normal(size=(2, 7))]
        Ks = [np.diag([1.0, 2.0]), np.eye(1) * 3.0, np.diag([0.5, 1.5])]
        for method in ("successive", "augmented"):
            M = m_matrix(Js, Ks, method)
            np.testing.assert_allclose(M[:2, :2], Ks[0], atol=1e-10)
            np.testing.assert_allclose(M[:2, 2:], 0.0, atol=1e-10)
        M = m_matrix(Js, Ks, "augmented")
        np.testing.assert_allclose(M[2:3, 3:], 0.0, atol=1e-10)
        self.assertGreater(np.abs(m_matrix(Js, Ks, "successive")[2:3, 3:]).max(), 1e-3)
        # block triangular: the eigenvalues of M are those of its diagonal blocks (cascade)
        diag = np.concatenate([np.linalg.eigvals(M[:2, :2]), np.linalg.eigvals(M[2:3, 2:3]), np.linalg.eigvals(M[3:, 3:])])
        np.testing.assert_allclose(np.sort(np.linalg.eigvals(M).real), np.sort(diag.real), atol=1e-9)

    def test_two_tasks_the_methods_coincide(self):
        Js = [RNG.normal(size=(2, 5)), RNG.normal(size=(2, 5))]
        v = [RNG.normal(size=2), RNG.normal(size=2)]
        np.testing.assert_allclose(priority_velocity(Js, v, "successive"), priority_velocity(Js, v, "augmented"), atol=1e-12)

    def test_projectors_do_not_commute(self):
        """Slide 28: N_a N_b != N_b N_a, and N_a N_b is not the projector N_ab."""
        a, b, _ = scalar_tasks(60, 0, 0)
        Na, Nb = null_projector(a), null_projector(b)
        self.assertGreater(np.abs(Na @ Nb - Nb @ Na).max(), 0.1)
        ab = np.vstack([a, b])
        self.assertGreater(np.abs(Na @ Nb - null_projector(ab)).max(), 0.1)
        np.testing.assert_allclose(ab @ null_projector(ab), 0.0, atol=1e-12)
        self.assertGreater(np.abs(b @ Na @ Nb).max(), 0.1)                 # task c can still move task b

    def test_orthogonal_a_b_makes_the_methods_equal(self):
        a, b, c = scalar_tasks(90, 30, 20)
        Ps, Pa = projectors([a, b, c], "successive"), projectors([a, b, c], "augmented")
        np.testing.assert_allclose(Ps[2], Pa[2], atol=1e-12)
        M = m_matrix([a, b, c], [np.eye(1)] * 3, "successive")
        self.assertAlmostEqual(M[1, 2], 0.0, places=12)

    def test_m23_when_b_is_orthogonal_to_c(self):
        """With b orthogonal to c only, M_23 = -J_b J_a^# J_a J_c^# K_c, not zero in general (slide 37)."""
        a, b, c = (RNG.normal(size=(1, 4)) for _ in range(3))
        c = c - (c @ b.T) / (b @ b.T) * b
        self.assertEqual(relationship(b, c)["kind"], "orthogonal")
        kc = 2.0
        M = m_matrix([a, b, c], [np.eye(1), np.eye(1), kc * np.eye(1)], "successive")
        expected = -(b @ pinv(a) @ a @ pinv(c) * kc)[0, 0]
        self.assertAlmostEqual(M[1, 2], expected, places=12)
        self.assertGreater(abs(M[1, 2]), 1e-4)
        # M_33 is still positive (slide 36: one orthogonal pair is enough for M_33)
        self.assertGreater(M[2, 2], 0.0)

    def test_successive_can_be_unstable_augmented_is_not(self):
        """c almost in the plane of a and b, with a large gain on c: an eigenvalue of M with negative
        real part for successive projections, all positive for augmented ones."""
        a, b, c = scalar_tasks(60, 30, 10)
        for kind in (relationship(a, b), relationship(a, c), relationship(b, c), relationship(np.vstack([a, b]), c)):
            self.assertEqual(kind["kind"], "independent")
        Ks = [np.eye(1), np.eye(1), 10 * np.eye(1)]
        re, im = eigenvalues(m_matrix([a, b, c], Ks, "successive"))
        self.assertLess(re.min(), -0.05)
        self.assertGreater(np.abs(im).max(), 0.1)
        re_aug, _ = eigenvalues(m_matrix([a, b, c], Ks, "augmented"))
        self.assertGreater(re_aug.min(), 0.1)
        # with a unit gain on c both methods converge
        self.assertGreater(eigenvalues(m_matrix([a, b, c], [np.eye(1)] * 3, "successive"))[0].min(), 0.0)

    def test_block_triangular_is_not_positive_definite(self):
        """Augmented: lower block triangular with positive diagonal blocks, so the errors converge;
        yet x~^T M x~ can be negative (the symmetric part is indefinite)."""
        a, b, c = scalar_tasks(20, 10, 15)
        M = m_matrix([a, b, c], [np.eye(1)] * 3, "augmented")
        self.assertGreater(eigenvalues(M)[0].min(), 0.0)
        self.assertLess(symmetric_eigenvalues(M).min(), 0.0)


class Relationships(unittest.TestCase):

    def test_examples_of_the_speaker_notes(self):
        """Slides 31-32 with n = 3: orthogonal (90 deg), dependent (0 deg), independent (45 deg)."""
        a = np.array([[1.0, 0.0, 0.0]])
        cases = {"orthogonal": ([[0.0, 1.0, 0.0]], 90.0), "dependent": ([[1.0, 0.0, 0.0]], 0.0),
                 "independent": ([[1.0, 1.0, 0.0]], 45.0)}
        for kind, (b, angle) in cases.items():
            r = relationship(a, np.array(b))
            self.assertEqual(r["kind"], kind)
            self.assertAlmostEqual(r["angle"], angle, places=6)

    def test_pseudoinverse_and_transpose_give_the_same_test(self):
        """Slide 32: J^# and J^T span the same space."""
        for _ in range(20):
            Ja, Jb = RNG.normal(size=(2, 5)), RNG.normal(size=(2, 5))
            if RNG.uniform() < 0.5:
                Jb[0] = Ja[1] * 2.0                                         # share a direction
            with_pinv = rank(pinv(Ja)) + rank(pinv(Jb)) > rank(np.hstack([pinv(Ja), pinv(Jb)]))
            with_transpose = rank(Ja.T) + rank(Jb.T) > rank(np.hstack([Ja.T, Jb.T]))
            self.assertEqual(with_pinv, with_transpose)
        self.assertAlmostEqual(row_space_angle([[1, 0, 0]], [[0, 0, 1]]), 90.0)

    def test_rank_condition_of_the_planar_example(self):
        """Slide 43, with x_c the end of link m (slide 42): c is independent of [J_a; J_b] when
        m <= n - 3 (so n >= 5). With m = n - 2 (the slide's bound) a single link joins c to the last
        link, and its fixed length ties the five task variables: rank 4, dependent."""
        for n in range(3, 10):
            lengths = RNG.uniform(0.5, 1.5, n)
            q = RNG.uniform(0.2, 0.9, n) * RNG.choice([-1, 1], n)
            Jab = np.vstack([link_jacobian(q, lengths), orientation_jacobian(n)])
            for m in range(2, n):
                Jc = link_jacobian(q, lengths, m)
                independent = relationship(Jab, Jc)["kind"] != "dependent"
                self.assertEqual(independent, m <= n - 3, msg=(n, m))
                self.assertEqual(rank(np.vstack([Jab, Jc])), 5 if m <= n - 3 else 5 - (m - n + 3))
                if independent:                                             # no pair is orthogonal
                    for pair in ((link_jacobian(q, lengths), orientation_jacobian(n)),
                                 (link_jacobian(q, lengths), Jc), (orientation_jacobian(n), Jc)):
                        self.assertNotEqual(relationship(*pair)["kind"], "orthogonal")


class Activation(unittest.TestCase):
    J = np.array([[-1.0, -0.5], [1.0, 1.0]])
    xd = np.array([0.1, 0.1])

    def test_activation_function(self):
        """Slide 45: zero inside the buffer's satisfied side, one when violated, smooth in between."""
        x = np.linspace(0.0, 2.0, 201)
        a = activation_upper(x, 1.5, 0.5)
        self.assertEqual(a[x <= 1.0].max(), 0.0)
        self.assertEqual(a[x >= 1.5].min(), 1.0)
        self.assertTrue(np.all(np.diff(a) >= 0))
        self.assertAlmostEqual(float(activation_upper(1.25, 1.5, 0.5)), 0.5)
        np.testing.assert_allclose(activation_lower(-x, -1.5, 0.5), a)
        np.testing.assert_allclose(activation_upper([0.9, 1.1], 1.0, 0.0), [0.0, 1.0])   # no buffer: a switch
        self.assertEqual(float(bell(0.0, 0.01, 0.02)), 0.02)
        self.assertEqual(float(bell(0.02, 0.01, 0.02)), 0.0)

    def test_slide_47_extremes(self):
        for A22, expected in ((1.0, [-0.3, 0.4]), (0.0, [-0.08, -0.04])):
            qd = icat([(self.J, np.diag([1.0, A22]), self.xd)], 2)
            np.testing.assert_allclose(qd, expected, atol=1e-9)
        np.testing.assert_allclose(self.J @ icat([(self.J, np.diag([1.0, 0.0]), self.xd)], 2), [0.1, -0.12], atol=1e-9)

    def test_slide_47_curves(self):
        """The figure of slide 47 (Fig. 4 of the paper, eta = 10): q_dot_2 crosses zero near
        A_22 = 0.3, x_dot_(2) near 0.62; task 1 is tracked except where the SVO term acts."""
        a = np.linspace(0, 1, 401)
        qd = np.array([icat([(self.J, np.diag([1.0, v]), self.xd)], 2) for v in a])
        xd = qd @ self.J.T
        self.assertAlmostEqual(a[np.argmin(np.abs(qd[:, 1]))], 0.30, delta=0.01)
        self.assertAlmostEqual(a[np.argmin(np.abs(xd[:, 1]))], 0.62, delta=0.02)
        self.assertLess(np.abs(xd[a >= 0.1, 0] - 0.1).max(), 2e-4)
        self.assertLess(np.abs(np.diff(qd, axis=0)).max(), 0.01)          # no jump anywhere

    def test_the_other_pseudo_inverses_jump(self):
        tiny = np.diag([1.0, 1e-4])
        off = np.diag([1.0, 0.0])
        # eq. 27: invariant to the weight, the full solution as soon as A_22 > 0
        np.testing.assert_allclose(weighted_pinv(self.J, tiny) @ self.xd, [-0.3, 0.4], atol=1e-9)
        np.testing.assert_allclose(weighted_pinv(self.J, off) @ self.xd, [-0.08, -0.04], atol=1e-9)
        # task oriented only (eq. 31): x_dot_(2) = A_22 * 0.1, then a jump at A_22 = 0
        to = regularized_pinv(self.J, tiny, None, peak=0.0) @ self.xd
        np.testing.assert_allclose(self.J @ to, [0.1, 1e-5], atol=1e-9)
        self.assertGreater(np.linalg.norm(to - weighted_pinv(self.J, off) @ self.xd), 0.1)
        # SVO only: continuous, but the transition is squeezed near A_22 = 0 (Fig. 1)
        a = np.linspace(0, 1, 1001)
        qd = np.array([svo_pinv(self.J, np.diag([1.0, v])) @ self.xd for v in a])
        progress = (qd[:, 1] - qd[0, 1]) / (qd[-1, 1] - qd[0, 1])
        self.assertGreater(a[progress < 0.1].max(), 0.03)
        self.assertLess(a[progress < 0.9].max(), 0.25)                   # 10 % to 90 % within [0.03, 0.25]
        self.assertLess(np.abs(np.diff(qd, axis=0)).max(), 0.01)          # continuous, yet steep
        full = np.array([icat([(self.J, np.diag([1.0, v]), self.xd)], 2) for v in (0.25, 0.5)])
        self.assertLess(full[:, 1].max(), 0.2)                            # regularized: still far from 0.4

    def test_prioritized_levels_without_regularization(self):
        """With activations 0 or 1, the plain prioritized solution is the one of the active rows."""
        J1, J2 = np.array([[0.0, 1.0, 0.0]]), RNG.normal(size=(2, 3))
        v1, v2 = np.array([0.3]), RNG.normal(size=2)
        qd = prioritized_weighted([(J1, np.eye(1), v1), (J2, np.eye(2), v2)], 3)
        np.testing.assert_allclose(J1 @ qd, v1, atol=1e-12)
        np.testing.assert_allclose(J2 @ qd, v2, atol=1e-12)                # 3 joints, 3 rows: both exact
        qd = prioritized_weighted([(J1, np.zeros((1, 1)), v1), (J2, np.eye(2), v2)], 3)
        np.testing.assert_allclose(qd, pinv(J2) @ v2, atol=1e-12)
        np.testing.assert_allclose(icat([(J1, np.zeros((1, 1)), v1), (J2, np.eye(2), v2)], 3), pinv(J2) @ v2, atol=1e-6)


class PaperExamples(unittest.TestCase):
    """Section 5.2 of Simetti and Casalino: a point robot in the plane (chi, gamma), buffer beta = 1,
    reference rates kappa (x* - x) toward the inner edge of each buffer."""
    beta, dt = 1.0, 0.01

    def simulate(self, start, levels_at, seconds=12.0):
        p = np.array(start, float)
        for _ in range(int(seconds / self.dt)):
            p = p + self.dt * icat(levels_at(p), 2)
        return p

    def test_examples_1_and_2_reach_the_region_where_all_hold(self):
        def levels(p):
            chi, gam = p
            A1 = np.diag([activation_lower(gam, 3, self.beta), activation_lower(chi, 1, self.beta)])
            A2 = np.diag([activation_upper(gam - chi, 0, self.beta)])
            return [(np.array([[0.0, 1.0], [1.0, 0.0]]), A1, np.array([4 - gam, 2 - chi])),
                    (np.array([[-1.0, 1.0]]), A2, np.array([-1 - (gam - chi)]))]
        for start in ((-4, 4.5), (-2, -4.5)):
            chi, gam = self.simulate(start, levels)
            self.assertGreater(gam, 3)
            self.assertGreater(chi, 1)
            self.assertLess(gam - chi, 0)

    def test_example_3_stops_inside_the_transition_zone(self):
        """Two incompatible objectives, gamma > 3 above gamma < -3: the robot stops in the buffer of
        the first, without chattering."""
        def levels(p):
            gam = p[1]
            J = np.array([[0.0, 1.0]])
            return [(J, np.diag([activation_lower(gam, 3, self.beta)]), np.array([4 - gam])),
                    (J, np.diag([activation_upper(gam, -3, self.beta)]), np.array([-4 - gam]))]
        chi, gam = self.simulate((-4, 4.5), levels)
        self.assertAlmostEqual(chi, -4.0, places=9)                         # moves vertically only
        self.assertTrue(3 < gam < 4, msg=gam)


if __name__ == "__main__":
    unittest.main()

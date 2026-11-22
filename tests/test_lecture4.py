"""Lecture 4: the demo sessions behave as their lessons say (every number quoted in a lesson is checked here)."""
from __future__ import annotations

import json
import unittest

import numpy as np

from sessions import runtime


def start(demo):
    token = json.loads(runtime.start(demo))["session"]

    def call(action, **payload):
        reply = json.loads(runtime.call(token, action, json.dumps(payload)))
        assert "error" not in reply, reply
        return reply
    return call


def finite(value):
    """No None (non-finite) anywhere in a JSON state."""
    if value is None:
        return False
    if isinstance(value, dict):
        return all(finite(v) for k, v in value.items() if k not in ("e_model", "time_5pct", "inverse_sigma_min", "preset"))
    if isinstance(value, list):
        return all(finite(v) for v in value)
    return True


class SelfMotions(unittest.TestCase):

    def test_slide_3(self):
        call = start("self-motions")
        S = call("preset", name="slide")
        np.testing.assert_allclose(S["ee"], [1.9, 1.0], atol=2e-3)                 # the figure of slide 3
        self.assertEqual((S["n"], S["m"], S["rank"], S["null_dim"]), (3, 2, 2, 1))
        self.assertLess(S["check_JN"], 1e-12)
        self.assertLess(S["ee_drift"], 1e-3)                                        # self-motion: the end effector stays
        B = call("self_motion", s=4.15)                                             # configuration B of the figure
        np.testing.assert_allclose(np.degrees(B["q"]), [71.0, -107.1, 76.1], atol=1.5)
        np.testing.assert_allclose(B["ee"], S["ee"], atol=1e-3)

    def test_no_redundancy_and_two_degrees(self):
        call = start("self-motions")
        S = call("preset", name="pose")
        self.assertEqual((S["m"], S["rank"], S["null_dim"]), (3, 3, 0))
        np.testing.assert_allclose(np.array(S["path_q"]) - S["q"], 0.0, atol=1e-12)  # nothing can move
        np.testing.assert_allclose(S["push_null"], 0.0, atol=1e-12)
        call("preset", name="slide")
        S = call("set", task="pose")                                                # badly conditioned, still rank 3
        self.assertEqual(S["null_dim"], 0)
        np.testing.assert_allclose(np.array(S["path_q"]) - S["q"], 0.0, atol=1e-12)
        S = call("preset", name="four")
        self.assertEqual((S["n"], S["null_dim"]), (4, 2))
        self.assertLess(S["ee_drift"], 1e-3)

    def test_near_a_singularity(self):
        call = start("self-motions")
        S = call("preset", name="stretched")
        self.assertAlmostEqual(S["inverse_sigma_min"], 16, delta=0.5)               # ~16 rad/s per m/s
        self.assertLess(call("preset", name="slide")["inverse_sigma_min"], 2)

    def test_drags_stay_inside_the_workspace(self):
        call = start("self-motions")
        S = call("drag", x=0.5, y=0.4)
        np.testing.assert_allclose(S["ee"], [0.5, 0.4], atol=1e-6)
        S = call("drag", x=10.0, y=10.0)
        self.assertLess(np.linalg.norm(S["ee"]), S["reach"])
        self.assertTrue(finite(S))
        for n in (4, 3):
            for task in ("pose", "position"):
                self.assertTrue(finite(call("set", n=n, task=task, joint=n - 1)))


class TaskControl(unittest.TestCase):

    def test_error_dynamics(self):
        call = start("task-control")
        S = call("preset", name="point")
        e = np.array(S["e_norm"])
        k = int(round(1.5 / S["dt"]))
        self.assertAlmostEqual(S["time_5pct"], 1.5, delta=0.01)                     # K = 2: ln 20 / 2
        self.assertTrue(0.03 < e[k] / e[0] < 0.06)
        self.assertLess(S["final_error"], 1e-4)

    def test_invariance(self):
        call = start("task-control")
        S = call("preset", name="secondary")
        self.assertLess(S["invariance_gap"], 1e-3)                                  # same task error, to O(dt^2)
        self.assertGreater(S["q_gap"], 1.0)                                         # a different posture
        self.assertLess(S["H"][-1], 0.25 * S["H_without"][-1])

    def test_tracking_a_circle(self):
        call = start("task-control")
        both = call("preset", name="circle")
        self.assertLess(max(both["e_norm"]), 2e-3)                                  # over the whole run
        self.assertLess(both["invariance_gap"], 2e-3)
        drift = call("preset", name="no-feedback")
        self.assertGreater(drift["final_error"], 0.015)                              # open-loop integration drifts
        lag = call("set", k=5.0, feedforward=False)
        self.assertAlmostEqual(lag["max_error_late"], 0.5 * 1.0 / 5.0, delta=0.01)   # R omega / k
        self.assertTrue(finite(call("set", reference="point", target=[9.0, 9.0], k=10, k0=5)))


class Projections(unittest.TestCase):

    def methods(self, S):
        return S["methods"]["successive"], S["methods"]["augmented"]

    def test_presets(self):
        call = start("projections")
        S = call("preset", name="orthogonal")
        self.assertTrue(S["same_projector"])
        np.testing.assert_allclose(S["methods"]["successive"]["M"], np.eye(3), atol=1e-12)
        S = call("preset", name="a-perp-b")
        self.assertEqual(S["pairs"]["ab"]["kind"], "orthogonal")
        self.assertTrue(S["same_projector"])
        S = call("preset", name="independent")
        succ, aug = self.methods(S)
        self.assertGreater(abs(succ["M"][1][2]), 0.1)
        self.assertEqual(aug["M"][1][2], 0.0)
        self.assertEqual((succ["status"], aug["status"]), ("converges", "converges"))

    def test_unstable_successive(self):
        S = start("projections")("preset", name="unstable")
        succ, aug = self.methods(S)
        self.assertEqual(S["pairs"]["c_ab"]["kind"], "independent")
        self.assertEqual(succ["status"], "diverges")
        self.assertLess(min(succ["eig_re"]), -0.5)
        self.assertGreater(max(np.abs(succ["eig_im"])), 0.1)
        steps = succ["steps"] - 1                                                    # stopped when the error exploded
        self.assertAlmostEqual(succ["final"][0], S["methods"]["augmented"]["errors"][0][0] * 0.99 ** steps, delta=1e-7)
        self.assertEqual(aug["status"], "converges")
        self.assertGreater(min(aug["eig_re"]), 0.5)

    def test_b_orthogonal_to_c(self):
        succ, aug = self.methods(start("projections")("preset", name="b-perp-c"))
        self.assertAlmostEqual(succ["M"][1][2], -0.375, places=6)
        self.assertGreater(succ["M"][2][2], 0.0)
        self.assertEqual(succ["status"], "converges")

    def test_dependent_conflict(self):
        S = start("projections")("preset", name="dependent")
        succ, aug = self.methods(S)
        self.assertEqual(S["pairs"]["c_ab"]["kind"], "dependent")
        self.assertLess(aug["final"][1], 1e-3)                                      # b kept
        self.assertAlmostEqual(aug["final"][2], 0.4, places=3)                     # c gives way
        self.assertAlmostEqual(succ["final"][1], 0.13, delta=0.005)                 # b disturbed by c
        self.assertAlmostEqual(min(aug["eig_re"]), 0.0, places=9)

    def test_sliders_at_their_extremes(self):
        call = start("projections")
        for payload in ({"ab": 0.0}, {"ab": 180.0, "elevation": 0.0}, {"elevation": 90.0, "kc": 30.0},
                        {"ka": 0.1, "kb": 30.0, "offset": -1.0}):
            self.assertTrue(finite(call("set", **payload)), msg=payload)


class PlanarChain(unittest.TestCase):

    def test_rank_test(self):
        call = start("planar-chain")
        S = call("preset", name="compatible")
        self.assertEqual((S["n"], S["m"]), (6, 3))
        self.assertEqual(S["ranks"], {"c": 2, "ab": 3, "abc": 5})
        self.assertTrue(S["independent"])
        self.assertNotIn("orthogonal", S["pairs"].values())
        S = call("preset", name="dependent")
        self.assertEqual((S["m"], S["ranks"]["abc"]), (4, 4))                       # m = n - 2: rank 4
        self.assertFalse(S["independent"])

    def test_both_converge_on_compatible_targets(self):
        S = start("planar-chain")("preset", name="compatible")
        for method in ("successive", "augmented"):
            self.assertLess(max(S["runs"][method]["final"]), 0.02, msg=method)

    def test_conflict_disturbs_b_only_with_successive_projections(self):
        S = start("planar-chain")("preset", name="conflict")
        succ, aug = S["runs"]["successive"]["final"], S["runs"]["augmented"]["final"]
        self.assertLess(max(succ[0], aug[0]), 1e-4)                                 # a: exact for both
        self.assertAlmostEqual(succ[1], 0.22, delta=0.005)                          # b: disturbed by c (rad)
        self.assertLess(aug[1], 0.005)                                              # b: protected
        self.assertAlmostEqual(aug[2], 0.23, delta=0.005)                           # c: gives way
        compatible = start("planar-chain")("preset", name="compatible")
        np.testing.assert_allclose(np.subtract(S["x_c"], compatible["x_c"]), [-0.3, -0.2], atol=1e-9)   # not clamped
        self.assertLess(np.linalg.norm(S["x_c"]), 3 * S["total"] / S["n"])           # within reach of 3 links

    def test_targets_out_of_reach_stay_bounded(self):
        call = start("planar-chain")
        for payload in ({"x_c": [5.0, 5.0]}, {"x_a": [-5.0, 0.0]}, {"n": 12, "m": 11}, {"n": 4}, {"ka": 10, "kb": 10, "kc": 10}):
            S = call("set", **payload)
            self.assertTrue(finite(S), msg=payload)
            for run in S["runs"].values():
                self.assertLess(run["max_speed"], 30.0, msg=payload)


class JointLimits(unittest.TestCase):

    def test_the_four_controllers(self):
        call = start("joint-limits")
        call("preset", name="redundancy")
        none = call("set", mode="none")
        self.assertAlmostEqual(none["max_q2"], 1.92, delta=0.005)                   # folds past the limit
        self.assertLess(none["final_error"], 1e-4)
        switch = call("set", mode="switch")
        self.assertLess(switch["max_q2"], 1.62)
        self.assertAlmostEqual(switch["max_jump"], 1.8, delta=0.1)                  # a jump when it switches on
        self.assertLess(switch["final_error"], 1e-4)
        self.assertLess(switch["q"][-1][1], 1.6)                                    # ends below the limit
        smooth = call("set", mode="smooth")
        self.assertTrue(1.3 <= smooth["max_q2"] < 1.33)                              # locked at the buffer edge
        self.assertGreater(smooth["final_error"], 0.05)
        self.assertGreater(smooth["saturated"], 5.0)
        reg = call("set", mode="regularized")
        self.assertAlmostEqual(reg["max_q2"], 1.50, delta=0.005)                    # inside the buffer
        self.assertAlmostEqual(reg["q"][-1][1], 1.46, delta=0.005)
        self.assertLess(reg["final_error"], 1e-3)                                   # the redundancy keeps the target
        self.assertLess(reg["max_jump"], 0.3)
        self.assertEqual(reg["flips"], 0)

    def test_the_target_is_sacrificed(self):
        call = start("joint-limits")
        call("preset", name="sacrifice")
        reg = call("set", mode="regularized")
        self.assertAlmostEqual(reg["max_q2"], 1.52, delta=0.005)
        self.assertAlmostEqual(reg["q"][-1][1], 1.47, delta=0.005)
        self.assertTrue(0 < reg["alpha"][-1] < 1)                                   # still in transition
        self.assertAlmostEqual(reg["final_error"], 0.10, delta=0.005)
        self.assertEqual(reg["flips"], 0)
        switch = call("set", mode="switch")
        self.assertGreater(switch["flips"], 3 * 20)                                 # chattering: > 20 reversals per second
        self.assertGreater(switch["time_over"], 1.0)

    def test_far_from_the_limit(self):
        call = start("joint-limits")
        call("preset", name="free")
        for mode in ("none", "switch", "smooth", "regularized"):
            S = call("set", mode=mode)
            self.assertLess(S["max_q2"], 1.3, msg=mode)
            self.assertLess(S["final_error"], 1e-3, msg=mode)
            self.assertEqual(max(S["alpha"]), 0.0, msg=mode)
        for beta in (0.05, 0.8):
            self.assertTrue(finite(call("set", beta=beta, target=[9.0, -9.0])))


if __name__ == "__main__":
    unittest.main()

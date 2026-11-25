"""Tests for intent features, horizon-monotone projection and the NN head. Need numpy (and torch for the NN)."""
import importlib.util
import unittest

HAVE_NP = importlib.util.find_spec("numpy") is not None and importlib.util.find_spec("sklearn") is not None
HAVE_TORCH = HAVE_NP and importlib.util.find_spec("torch") is not None
if HAVE_NP:
    import numpy as np
    from competition import intent_features as itf
    from competition import risk_features as rf
    from competition.cv_risk_models import monotone


def telemetry(speed=1.0, goal=10.0):
    tel = np.zeros((9, 9))
    tel[:, 4] = tel[:, 5] = speed
    tel[:, 6] = goal
    return tel


@unittest.skipUnless(HAVE_NP, "numpy/sklearn not installed")
class IntentTests(unittest.TestCase):
    def test_crossing_gap_per_action(self):
        # person 2 m ahead, 1 m to the side, walking toward the path at 0.5 m/s -> crosses in 2 s at f = 2 m
        # yaw 0: robot forward = episode +x, side = episode +z. z(t) = 1.0 - 0.5 t (t <= 0 observed)
        pos = np.stack([np.full(9, 2.0), 1.0 - 0.5 * rf.T_OBS], 1)
        f = dict(zip(itf.FEATURE_NAMES, itf.episode_intent(telemetry(), pos, np.full(9, 200))))
        self.assertAlmostEqual(f["t_cross"], 2.0, places=5)
        self.assertAlmostEqual(f["f_cross"], 2.0, places=5)
        # forward: robot travels 0.1 + 1.9 = 2.0 m by t=2 -> gap 0 (collision course)
        self.assertAlmostEqual(f["gap_forward"], 0.0, places=5)
        # stop: robot only moves the pending tick (0.1 m) -> person crosses 1.9 m ahead
        self.assertAlmostEqual(f["gap_stop"], 1.9, places=5)
        self.assertGreater(f["gap_slow"], f["gap_forward"])
        self.assertGreater(f["v_side_toward"], 0)

    def test_no_crossing_when_walking_away(self):
        pos = np.stack([np.full(9, 2.0), 1.0 + 0.5 * rf.T_OBS], 1)   # z(t) = 1.0 + 0.5 t: moving away from the path
        f = dict(zip(itf.FEATURE_NAMES, itf.episode_intent(telemetry(), pos, np.full(9, 200))))
        self.assertEqual(f["t_cross"], itf.NO_CROSS)
        self.assertEqual(f["gap_forward"], itf.NO_CROSS)

    def test_started_moving(self):
        z = np.where(rf.T_OBS < -0.4, 1.0, 1.0 - 0.8 * (rf.T_OBS + 0.4))
        pos = np.stack([np.full(9, 3.0), z], 1)
        f = dict(zip(itf.FEATURE_NAMES, itf.episode_intent(telemetry(), pos, np.full(9, 200))))
        self.assertEqual(f["started"], 1.0)
        self.assertEqual(f["stopped"], 0.0)

    def test_monotone_projection(self):
        p = np.array([[0.5, 0.2, 0.1, 0.1, 0.3, 0.2, 0.0, 0.0, 0.1]])
        np.testing.assert_allclose(monotone(p), [[0.8 / 3] * 3 + [0.1, 0.25, 0.25] + [0.0, 0.0, 0.1]])
        ok = np.array([[0.1, 0.2, 0.3] * 3])
        np.testing.assert_allclose(monotone(ok), ok)


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class NNTests(unittest.TestCase):
    def test_head_monotone_and_shapes(self):
        import torch
        from competition.nn_model import RiskNet, monotone_head
        p = monotone_head(torch.randn(50, 9) * 5).view(-1, 3, 3)
        self.assertTrue(bool((p[..., 1] >= p[..., 0]).all() and (p[..., 2] >= p[..., 1]).all()))
        self.assertTrue(bool(((p >= 0) & (p <= 1)).all()))
        torch.manual_seed(0)
        m = RiskNet(9, 20, width=8, stem_stride=2)
        out = m(torch.randn(2, 9, 9, 48, 64), torch.randn(2, 20))
        self.assertEqual(tuple(out.shape), (2, 9))


if __name__ == "__main__":
    unittest.main()

"""Tests for human_state geometry/perception helpers and risk_features. Need numpy (baseline env)."""
import importlib.util
import unittest

HAVE_NP = importlib.util.find_spec("numpy") is not None
if HAVE_NP:
    import numpy as np
    from competition import human_state as hs
    from competition import risk_features as rf

K = [[152.5, 0.0, 127.5], [0.0, 152.5, 95.5], [0.0, 0.0, 1.0]]


def pose(x=0.0, z=0.0, yaw=0.0, height=0.58):
    """camera_to_episode for a camera at (x, height, z) looking along ground direction [cos yaw, -sin yaw].

    Camera -z (forward) maps to episode (cos yaw, 0, -sin yaw); camera +x (right) to the side vector
    [sin yaw, 0, cos yaw] ... with right = forward x up.
    """
    fwd = np.array([np.cos(yaw), 0.0, -np.sin(yaw)])
    up = np.array([0.0, 1.0, 0.0])
    right = np.cross(fwd, up)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = right, up, -fwd, [x, height, z]
    return T


@unittest.skipUnless(HAVE_NP, "numpy not installed")
class GeometryTests(unittest.TestCase):
    def test_backproject_project_roundtrip(self):
        Km, T = np.array(K), pose(1.0, -0.5, 0.4)
        rng = np.random.default_rng(0)
        u, v, d = rng.uniform(0, 255, 50), rng.uniform(0, 191, 50), rng.uniform(0.5, 7.5, 50)
        P = hs.backproject(d, u, v, Km, T)
        u2, v2, d2 = hs.project(P, Km, T)
        np.testing.assert_allclose(np.stack([u2, v2, d2]), np.stack([u, v, d]), atol=1e-9)

    def test_documented_convention_centre_pixel_is_forward(self):
        # DataDescription: camera point [(u-cx)d/fx, -(v-cy)d/fy, -d]; the principal point looks straight ahead.
        P = hs.backproject(np.array(2.0), np.array(127.5), np.array(95.5), np.array(K), pose(0, 0, 0))
        np.testing.assert_allclose(P, [2.0, 0.58, 0.0], atol=1e-12)
        # top image rows look up (pixel row zero is the top row)
        self.assertGreater(hs.backproject(np.array(2.0), np.array(127.5), np.array(0.0), np.array(K), pose())[1], 0.58)

    def test_patch_view_and_labels(self):
        m = np.zeros((9, hs.H, hs.W), bool)
        m[:, :4, :4] = True       # exactly patch (0, 0)
        m[:, 4:6, 4:8] = True     # half of patch (1, 1)
        lab = hs.patch_labels(m)
        self.assertEqual(lab.shape, (9, hs.GH, hs.GW))
        self.assertEqual(lab[0, 0, 0], 1.0)
        self.assertEqual(lab[0, 1, 1], 0.5)
        self.assertEqual(lab.sum(), 9 * 1.5)

    def test_background_depth_sees_static_scene(self):
        # flat wall at 3 m seen from a camera moving forward: other frames see the same wall, residual ~0
        Km = np.array(K)
        T = np.stack([pose(0.05 * f, 0, 0) for f in range(9)])
        dmed = np.stack([np.full((hs.GH, hs.GW), 3.0 - 0.05 * f) for f in range(9)])
        bg_max, _, n = hs.background_depth(dmed, Km, T)
        centre = (slice(16, 32), slice(20, 44))
        np.testing.assert_allclose((bg_max - dmed)[4][centre], 0, atol=1e-6)
        # Forward splatting from farther frames leaves occasional holes (grid spacing > 1 patch);
        # nan-aware reductions ignore them, so most but not all patches are seen by all 8 other frames.
        self.assertGreaterEqual(n[4][centre].min(), 6)
        self.assertGreater(n[4][centre].mean(), 7.5)


@unittest.skipUnless(HAVE_NP, "numpy not installed")
class PositionEstimateTests(unittest.TestCase):
    def _geom(self, centre_x=3.0, centre_z=0.0):
        pts = np.full((9, hs.GH, hs.GW, 3), np.nan)
        pts[:, 10:20, 30:34] = [centre_x, 1.0, centre_z]
        return {"points": pts, "camera": np.tile([0.0, 0.58, 0.0], (9, 1))}

    def test_threshold_gate_and_ray_offset(self):
        prob = np.zeros((9, hs.GH, hs.GW), np.float32)
        prob[:, 10:20, 30:34] = 0.9
        prob[8] = 0.0
        prob[8, 10, 30] = 0.9                       # one patch only: below min_patches
        pos, cnt = hs.estimate_positions(prob, self._geom(), min_patches=3)
        np.testing.assert_allclose(pos[0], [3.0, 0.0])
        self.assertTrue(np.isnan(pos[8]).all())
        self.assertEqual(cnt[0], 40)
        pos, _ = hs.estimate_positions(prob, self._geom(), min_patches=3, ray_offset=0.12)
        np.testing.assert_allclose(pos[0], [3.12, 0.0], atol=1e-6)   # pushed away from the camera

    def test_frame_descriptor(self):
        prob = np.zeros((hs.GH, hs.GW), np.float32)
        self.assertIsNone(hs.frame_descriptor(prob, self._geom()["points"][0], np.array([0, .58, 0]), 0))
        prob[10:20, 30:34] = 0.9
        d, med, rn, an = hs.frame_descriptor(prob, self._geom()["points"][0], np.array([0, .58, 0]), 4)
        self.assertEqual(len(d), len(hs.FRAME_DESCRIPTORS))
        np.testing.assert_allclose(med, [3.0, 0.0])
        np.testing.assert_allclose(rn, [1.0, 0.0])
        self.assertAlmostEqual(abs(float(rn @ an)), 0.0)
        self.assertEqual(d[list(hs.FRAME_DESCRIPTORS).index("dist")], 3.0)


@unittest.skipUnless(HAVE_NP, "numpy not installed")
class RiskFeatureTests(unittest.TestCase):
    def test_robot_frame_matches_documented_yaw(self):
        p, fwd, side = rf.robot_frame(np.array([1.0, 0, 2.0, np.pi / 2, 0, 0, 0, 0, 0]))
        np.testing.assert_allclose(p, [1.0, 2.0])
        np.testing.assert_allclose(fwd, [0.0, -1.0], atol=1e-12)   # [cos yaw, -sin yaw]
        np.testing.assert_allclose(side, [1.0, 0.0], atol=1e-12)   # [-forward_z, forward_x]

    def test_velocity_recovery_still_clamp_and_outliers(self):
        t = rf.T_OBS
        moving = np.stack([2 + 0.8 * t, 1 - 0.3 * t], 1)
        p, v, _ = rf.human_velocity(moving)
        np.testing.assert_allclose(v, [0.8, -0.3], atol=1e-9)
        np.testing.assert_allclose(p, [2, 1], atol=1e-9)
        jitter = np.array([[3.0, 0.0]] * 9) + np.random.default_rng(1).normal(0, 0.01, (9, 2))
        _, v, _ = rf.human_velocity(jitter)
        np.testing.assert_array_equal(v, [0, 0])                     # within noise -> still
        bad = moving.copy()
        bad[6] += [1.0, 1.0]                                         # one wild frame
        _, v, _ = rf.human_velocity(bad)
        np.testing.assert_allclose(v, [0.8, -0.3], atol=1e-6)
        none, v, _ = rf.human_velocity(np.full((9, 2), np.nan))
        self.assertIsNone(none)

    def test_closest_approach_orders_actions(self):
        tel = np.zeros((9, 9))
        tel[:, 4] = tel[:, 5] = 1.0          # pending and reference speed 1 m/s
        tel[:, 6] = 10.0                     # goal 10 m ahead
        z = {"telemetry": tel, "angular_velocity": np.zeros(9)}
        human = np.tile([2.0, 0.0], (9, 1))  # standing 2 m ahead on the path
        f = dict(zip(rf.FEATURE_NAMES, rf.episode_features(z, human, np.full(9, 200))))
        self.assertLess(f["min_dist_cv_forward_3s"], 0.11)
        self.assertGreater(f["min_dist_cv_slow_3s"], f["min_dist_cv_forward_3s"])
        self.assertAlmostEqual(f["min_dist_cv_stop_3s"], 1.9, places=5)   # one pending tick, then stopped
        self.assertGreaterEqual(f["min_dist_cv_forward_1s"], f["min_dist_cv_forward_3s"])
        self.assertEqual(f["h_speed"], 0.0)

    def test_goal_arrival_ends_evaluation(self):
        tel = np.zeros((9, 9))
        tel[:, 4] = tel[:, 5] = 1.0
        tel[:, 6] = 1.0                      # goal 1 m ahead: arrival (within 0.25 m) after 0.75 m
        z = {"telemetry": tel, "angular_velocity": np.zeros(9)}
        human = np.tile([2.0, 0.0], (9, 1))
        f = dict(zip(rf.FEATURE_NAMES, rf.episode_features(z, human, np.full(9, 200))))
        self.assertAlmostEqual(f["t_goal_forward"], 0.8)
        self.assertGreater(f["min_dist_cv_forward_3s"], 1.0)    # never gets past the goal


if __name__ == "__main__":
    unittest.main()

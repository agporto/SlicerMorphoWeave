import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

MODULE_DIR = Path(__file__).resolve().parents[2]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from Resources.Python import FastSSM


class AdaptiveRefinerTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(32)
        self.vertices = [rng.normal(size=(70, 3)) for _ in range(5)]
        self.start = rng.normal(size=(5, 3, 3))
        self.manual = self.start + rng.normal(scale=0.1, size=self.start.shape)

    def test_analytic_residual_matches_explicit_leave_one_out(self):
        rng = np.random.default_rng(42)
        features = rng.normal(size=(5, 3, 7))
        offsets = self.manual - self.start
        _, residuals = FastSSM._ridge(features, offsets, 0.5)
        for landmark in range(3):
            x, y = features[:, landmark], offsets[:, landmark]
            penalty = 0.5 * np.sum((x - x.mean(0)) ** 2) / len(x)
            for i in range(len(x)):
                inputs, target = np.delete(x, i, 0), np.delete(y, i, 0)
                centered = inputs - inputs.mean(0)
                weights = np.linalg.solve(centered.T @ centered + penalty * np.eye(x.shape[1]),
                                          centered.T @ (target - target.mean(0)))
                prediction = (x[i] - inputs.mean(0)) @ weights + target.mean(0)
                np.testing.assert_allclose(residuals[i, landmark], y[i] - prediction, atol=1e-12)

    def test_learned_branches_and_weight_archive_round_trip(self):
        model = FastSSM.AdaptiveRefiner.fit(self.vertices, self.start, self.manual)
        self.assertEqual([len(b) for b in model.branches], [3, 3])
        error = np.median(np.linalg.norm(self.manual - self.start, axis=2))
        for branch, radius in zip(model.branches, (np.clip(7 * error, 1, 3),
                                                    np.clip(5 * error, 0.6, 2.6))):
            self.assertEqual(branch[0][1].shape, (3, 369, 3))
            self.assertAlmostEqual(branch[0][3], radius)
        start = self.start[0].copy()
        expected = model.predict(self.vertices[0], start)
        np.testing.assert_array_equal(start, self.start[0])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "learned.npz"
            model.save(path)
            saved = FastSSM.AdaptiveRefiner.load(path)
        np.testing.assert_array_equal(saved.predict(self.vertices[0], start), expected)

    def test_constant_offsets_and_invalid_models(self):
        model = FastSSM.AdaptiveRefiner.fit(self.vertices, self.start, self.start + 0.25)
        np.testing.assert_allclose(model.predict(self.vertices[0], self.start[0]), self.start[0] + 0.25)
        for invalid in (dict(count=1), dict(b0_1_0=np.zeros((2, 369))), dict(b1_2_3=-1),
                        dict(b0_0_1=np.full((3, 369, 3), np.nan))):
            with self.assertRaises(ValueError):
                FastSSM.AdaptiveRefiner.from_arrays(dict(model.to_arrays(), **invalid))
        with self.assertRaises(ValueError):
            model.predict(self.vertices[0], self.start[0, :2])
        with self.assertRaises(ValueError):
            FastSSM.AdaptiveRefiner.fit(self.vertices[:2], self.start[:2], self.manual[:2])


class FastSSMTransferTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(78)
        mean = rng.normal(size=(90, 3)) * [3, 2, 1]
        self.atlas = dict(Y=mean, modes=np.zeros((mean.size, 1)), eig=np.array([4.0]),
                          proj=np.eye(3, len(mean)))
        self.refiner = SimpleNamespace(predict=Mock(side_effect=lambda v, p: p))
        self.rotation = Rotation.from_euler("xyz", [7, 9, 13], degrees=True).as_matrix()
        self.cloud = 2.3 * mean @ self.rotation + [8, -11, 3]

    def _run(self, register, **kwargs):
        with patch.dict(sys.modules, rustcpd=SimpleNamespace(register_atlas=register)):
            return FastSSM.transfer(self.cloud, self.cloud, self.atlas, self.refiner, **kwargs)

    def test_pca_acceptance_and_fallback(self):
        for angle, accepted in [(54, True), (56, False)]:
            rotation = Rotation.from_euler("z", angle, degrees=True).as_matrix()
            self.cloud = self.atlas["Y"] @ rotation + [3, -1, 8]
            register = Mock(side_effect=lambda target, *a, **kw: SimpleNamespace(
                points=target, rotation=np.eye(3), coefficients=np.zeros(1)))
            landmarks, dense, diagnostics = self._run(register)
            self.assertEqual(diagnostics["coarse_used"], accepted)
            self.assertFalse(diagnostics["retried"])
            self.assertEqual(register.call_count, 1)
            np.testing.assert_allclose(dense, self.cloud, atol=1e-12)
            np.testing.assert_allclose(landmarks, self.cloud[:3], atol=1e-12)

    def test_conditional_six_starts_choose_smallest_gap(self):
        for initial_gap, coefficient in [(0.001, 4.2), (50, 0)]:
            starts = []

            def register(target, *args, **kwargs):
                starts.append(target)
                gap = initial_gap if len(starts) == 1 else (0 if len(starts) == 3 else 10)
                return SimpleNamespace(points=target + gap, rotation=np.eye(3),
                                       coefficients=np.array([coefficient if len(starts) == 1 else 0]))

            landmarks, dense, diagnostics = self._run(register)
            self.assertEqual(len(starts), 7)
            self.assertTrue(diagnostics["retried"])
            self.assertFalse(diagnostics["review"])
            self.assertAlmostEqual(diagnostics["coefficient_rms"], coefficient / 2)
            self.assertAlmostEqual(diagnostics["final_spacing_ratio"], 0)
            np.testing.assert_allclose(dense, self.cloud, atol=1e-12)
            np.testing.assert_allclose(landmarks, self.cloud[:3], atol=1e-12)

    def test_global_pose_uses_final_ssm_frame_and_skips_extra_registration(self):
        residual = Rotation.from_euler("y", 10, degrees=True).as_matrix()
        register = Mock(side_effect=lambda target, *a, **kw: SimpleNamespace(
            points=target, rotation=residual, coefficients=np.array([5.0])))
        with patch.object(FastSSM, "_orientation", side_effect=AssertionError):
            landmarks, dense, diagnostics = self._run(register, pose_rotation=self.rotation)
        self.assertEqual(register.call_count, 1)
        self.assertFalse(diagnostics["retried"])
        self.assertTrue(diagnostics["review"])
        aligned = (self.cloud - self.cloud.mean(0)) @ (residual @ self.rotation).T
        normalized = aligned * (20 / np.linalg.norm(np.ptp(aligned, axis=0)))
        vertices, start = self.refiner.predict.call_args[0]
        np.testing.assert_allclose(vertices, normalized, atol=1e-12)
        np.testing.assert_allclose(start, normalized[:3], atol=1e-12)
        np.testing.assert_allclose(landmarks, self.cloud[:3], atol=1e-12)
        np.testing.assert_allclose(dense, self.cloud, atol=1e-12)

    def test_rejects_bad_inputs_before_registration(self):
        with self.assertRaises(ValueError):
            self._run(None, pose_rotation=np.diag([1, 1, -1]))
        with self.assertRaises(ValueError):
            FastSSM.plain_fit(np.ones((5, 3)), self.atlas)
        self.atlas["eig"][:] = 0
        with self.assertRaises(ValueError):
            self._run(None)

    def test_native_fixed_scale_keeps_atlas_units(self):
        try:
            import rustcpd
        except ImportError:
            self.skipTest("rustcpd is unavailable")
        if not hasattr(rustcpd, "register_atlas"):
            self.skipTest("rustcpd does not include atlas registration")
        mean = self.atlas["Y"]
        target = 1.2 * mean + [1, 2, 3]
        dense = FastSSM.plain_fit(target, self.atlas, with_scale=False)
        self.assertAlmostEqual(np.linalg.norm(dense - dense.mean(0)), np.linalg.norm(mean - mean.mean(0)))


if __name__ == "__main__":
    unittest.main()

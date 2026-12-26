"""Exercise the production transfer logic at the Slicer boundary."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

TEST_DIR = Path(__file__).resolve().parent
for folder in (TEST_DIR, TEST_DIR.parents[1]):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from LogicTestSupport import Node, load_logic, polydata, slicer_boundary
from Resources.Python import FastSSM, FastSSMTraining, PoseEMTemplate


class FastTransferTest(unittest.TestCase):
    def setUp(self):
        self.slicer = slicer_boundary()
        self.slicer.util.arrayFromModelPoints = lambda node: node.points
        self.logic, self.ns = load_logic(self.slicer)
        self.ns.update(run_fast_pose_em_registration=PoseEMTemplate.run_fast_pose_em_registration,
                       transform_points=PoseEMTemplate.transform_points)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.path = self.root / "fastssm.npz"
        rng = np.random.default_rng(118)
        self.y = rng.normal(size=(400, 3)) * [4, 2, 1]
        self.sparse = self.y[:6].copy()
        self.corr_node = Node(points=self.y)
        self.lm_node = Node(points=self.sparse)
        self.table = SimpleNamespace(GetAttribute=lambda key: str(self.path))
        self.modes = rng.normal(size=(self.y.size, 1))
        self.modes /= np.linalg.norm(self.modes)
        self.data = dict(mean=self.y, U=self.modes.reshape(-1, 3, 1), eig=np.array([.05]))
        self.logic._get_ssm_base = lambda table: self.data
        starts = np.array([self.sparse] * 3)
        self.offset = np.array([.015, -.01, .012])
        refiner = FastSSM.AdaptiveRefiner.fit([self.y] * 3, starts, starts + self.offset)
        np.savez(self.path, format_version=1, template_dense=self.y, template_sparse=self.sparse,
                 Y=self.y, modes=self.modes, eig=self.data["eig"], proj=np.eye(6, len(self.y)),
                 with_scale=True, **refiner.to_arrays())

    def prepare(self, method, **kwargs):
        return self.logic.prepareFastTransfer(
            self.table, self.corr_node, self.lm_node,
            dict(transferMethod=method, poseParallel=False, skipFineCPD=True, **kwargs))

    def test_incomplete_and_unknown_methods_cannot_silently_fall_back(self):
        for method in ("fast_pose", "fast_ssm", "fast_pose_ssm"):
            with self.assertRaisesRegex(ValueError, "complete surfaces"):
                self.prepare(method, targetCoverage=.75)
        with self.assertRaisesRegex(ValueError, "Unknown transfer"):
            self.prepare("misspelled")
        with self.assertRaisesRegex(ValueError, "fastssm.npz"):
            self.prepare("fast_ssm", fastSSMPath=str(self.root / "missing.npz"))
        self.lm_node.points = self.sparse[::-1]
        with self.assertRaisesRegex(ValueError, "point order"):
            self.prepare("fast_pose_ssm")

    @unittest.skipUnless(importlib.util.find_spec("rustcpd"), "rustcpd is unavailable")
    def test_direct_methods_native_frames(self):
        for method, degrees in (("fast_ssm", 22), ("fast_pose_ssm", 136), ("fast_pose", 136)):
            with self.subTest(method=method):
                rotation = Rotation.from_euler("y", degrees, degrees=True).as_matrix()
                target = 1.23 * self.y @ rotation + [231., -121., 78.]
                state = self.prepare(method)
                predicted, dense, info = self.logic.runFastTransfer(state, Node(points=target))
                np.testing.assert_allclose(dense, target, atol=.02)
                self.assertFalse(info["review"])
                if method == "fast_pose":
                    np.testing.assert_allclose(predicted, target[:6], atol=.02)
                else:
                    h = 20 / np.linalg.norm(np.ptp(1.23 * self.y, axis=0))
                    np.testing.assert_allclose(predicted, target[:6] + self.offset @ rotation / h, atol=.02)
                self.assertEqual("fast_pose" in info, method != "fast_ssm")
                self.assertEqual("final_spacing_ratio" in info, method != "fast_pose")

    def test_global_uses_rotation_transpose_and_keeps_pose_warning(self):
        state = self.prepare("fast_pose_ssm", skipScaling=True)
        rotation = Rotation.from_euler("x", 72, degrees=True).as_matrix()
        pose = SimpleNamespace(rotation=rotation, final_parameters={"fast_pose": {"review": True}})
        self.ns["run_fast_pose_em_registration"] = Mock(return_value=pose)
        with patch.object(FastSSM, "transfer", return_value=(self.sparse, self.y, {"review": False})) as transfer:
            _, _, info = self.logic.runFastTransfer(state, Node(points=self.y))
        np.testing.assert_array_equal(transfer.call_args.kwargs["pose_rotation"], rotation.T)
        self.assertTrue(transfer.call_args.kwargs["with_scale"])
        self.assertTrue(info["review"])

    def test_batch_loads_once_preserves_predictions_and_reports_review(self):
        targets, output = self.root / "targets", self.root / "out"
        targets.mkdir()
        for name in ("A.ply", "B.ply"):
            (targets / name).touch()

        def load(path):
            return self.slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", path)

        def save(node, path):
            Path(path).write_text(json.dumps(node.points.tolist()))
            return True

        self.slicer.util.loadModel, self.slicer.util.saveNode = load, save
        self.logic.runPointProjection = Mock(side_effect=AssertionError("changed corrected landmarks"))
        corrected = self.sparse + self.offset
        self.logic.runFastTransfer = Mock(side_effect=[
            (corrected, self.y, dict(method="fast_ssm", review=flag, retried=True,
             final_spacing_ratio=gap, final_coefficient_rms=.2)) for flag, gap in [(True, 1.3), (False, .8)]])
        with patch.object(FastSSMTraining, "load_model", wraps=FastSSMTraining.load_model) as loader:
            result = self.logic.runLandmarkBatch(
                Node(polydata(self.y, [[0, 1, 2]])), self.corr_node, self.lm_node, str(targets), str(output),
                False, .2, dict(transferMethod="fast_ssm", skipOptimization=False, featureFreeRigid=False),
                self.table)
        loader.assert_called_once()
        self.logic.runPointProjection.assert_not_called()
        self.assertEqual(result["succeeded"], 2, result)
        self.assertEqual(len(result["warnings"]), 1)
        self.assertIn("A.ply", result["warnings"][0])
        diagnostics = json.loads((output / "fast_transfer_diagnostics.json").read_text())
        self.assertEqual([d["review"] for d in diagnostics], [True, False])
        np.testing.assert_array_equal(json.loads((output / "A.mrk.json").read_text()), corrected)
        self.assertFalse(self.slicer.mrmlScene.nodes)
        self.assertFalse(self.slicer.app.paused)


if __name__ == "__main__":
    unittest.main()

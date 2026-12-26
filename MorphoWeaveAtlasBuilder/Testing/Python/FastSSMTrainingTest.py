"""Training regressions using real AtlasBuilder geometry and Model Library PCA."""

import ast
import importlib.util
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
with mock.patch.object(sys, "path", [str(ROOT / "MorphoWeaveLandmarkTransfer"), str(Path(__file__).parent)] + sys.path):
    from Resources.Python import FastSSMTraining as training
    from Resources.Python.FastSSM import transfer
    import AtlasBuilderCorrectnessTest as fixture


def _pca_function():
    path = ROOT / "MorphoWeaveModelLibrary" / "MorphoWeaveModelLibrary.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "build_ssm")
    method.decorator_list = []
    namespace = {"np": np}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["build_ssm"]


class FastSSMTrainingTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "fastssm.npz"
        rng = np.random.default_rng(761)
        self.template = rng.normal(size=(80, 3)) * [1., 2., 3.]
        self.sparse = self.template[:4] + .005
        self.vertices = [self.template * [1 + .01*i, 1 - .005*i, 1] for i in range(6)]
        self.manual = np.array([v[:4] + .005 for v in self.vertices])
        self.build = _pca_function()

    def train(self, **kwargs):
        training.train_model(self.path, self.vertices, self.vertices, self.manual,
                             self.template, self.sparse, self.build, **kwargs)

    def test_voxels_deterministic_and_scale_equivariant(self):
        points = np.random.default_rng(33).normal(size=(9000, 3))
        sampled = training.sample_cloud(points)
        self.assertTrue(1800 < len(sampled) < 2200)
        np.testing.assert_array_equal(sampled, training.sample_cloud(points))
        np.testing.assert_allclose(training.sample_cloud(points * 5 + 3), sampled * 5 + 3, atol=1e-10)
        with self.assertRaises(ValueError):
            training.sample_cloud(np.ones((8, 3)))

    def test_cross_fitting_excludes_own_pca_and_normalizes_training_surfaces(self):
        seen = []
        def fit(cloud, atlas, atlas_scale, with_scale):
            i = next(i for i, v in enumerate(self.vertices) if np.isclose(v[:, 0].max(), cloud[:, 0].max()))
            train = [v for j, v in enumerate(self.vertices) if j % 5 != i % 5]
            np.testing.assert_allclose(atlas["Y"], np.mean(train, axis=0), rtol=1e-6)
            self.assertFalse(with_scale)
            self.assertEqual(atlas_scale, 1.)
            seen.append(i)
            return self.vertices[i]
        with mock.patch.object(training, "plain_fit", side_effect=fit), mock.patch.object(
            training.AdaptiveRefiner, "fit", wraps=training.AdaptiveRefiner.fit
        ) as refine:
            self.train(with_scale=False)
        self.assertEqual(sorted(seen), list(range(6)))
        surfaces, starts, truth = refine.call_args.args
        for v, s, y, raw, manual in zip(surfaces, starts, truth, self.vertices, self.manual):
            scale = 20 / np.linalg.norm(np.ptp(raw, axis=0))
            np.testing.assert_allclose(v, (raw - raw.mean(0)) * scale, atol=1e-12)
            np.testing.assert_allclose(y, (manual - raw.mean(0)) * scale, atol=1e-12)
            self.assertTrue(np.isfinite(s).all())
        atlas, _ = training.load_model(self.path, self.template, self.sparse)
        np.testing.assert_allclose(atlas["Y"], np.mean(self.vertices, axis=0), rtol=1e-6)
        np.testing.assert_allclose(atlas["proj"] @ self.template, self.sparse, atol=1e-11)
        self.assertFalse(atlas["with_scale"])

    def test_mismatched_templates_and_incomplete_or_failed_generations(self):
        with mock.patch.object(training, "plain_fit", return_value=self.template):
            self.train()
            original = self.path.read_bytes()
            training.load_model(self.path, self.template.astype("f4"), self.sparse.astype("f4"))
            for dense, sparse in ((self.template[::-1], self.sparse), (self.template, self.sparse[::-1])):
                with self.assertRaisesRegex(ValueError, "point order"):
                    training.load_model(self.path, dense, sparse)
            with mock.patch.object(training, "load_model", side_effect=ValueError("staged generation failed")):
                with self.assertRaisesRegex(ValueError, "staged"):
                    self.train()
            self.assertEqual(self.path.read_bytes(), original)
            self.assertEqual(list(self.path.parent.iterdir()), [self.path])
            self.vertices = self.vertices[:2]
            with self.assertRaisesRegex(ValueError, "three paired"):
                self.train()
        np.savez(self.path, format_version=1)
        with self.assertRaisesRegex(ValueError, "fastssm"):
            training.load_model(self.path, self.template, self.sparse)

    def test_training_pair_checks_and_dependency_guard(self):
        namespace = fixture.load_classes(fixture.SlicerBoundary())
        logic = namespace["MorphoWeaveAtlasBuilderLogic"]()
        directory = self.path.parent
        for i in range(3):
            (directory / f"{i}.ply").touch()
            (directory / f"{i}.mrk.json").touch()
        logic.checkTrainingPairs(directory, directory)
        (directory / "0.stl").touch()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            logic.checkTrainingPairs(directory, directory)
        (directory / "0.stl").unlink()
        (directory / "0.ply").unlink()
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            logic.checkTrainingPairs(directory, directory)
        widget = namespace["MorphoWeaveAtlasBuilderWidget"]()
        packages = types.SimpleNamespace(pip_ensure=mock.Mock())
        slicer = types.SimpleNamespace(packaging=packages)
        with mock.patch.dict(sys.modules, {"slicer": slicer, "slicer.packaging": packages,
                                          "rustcpd": types.SimpleNamespace(__version__="3.0.0")}):
            with self.assertRaisesRegex(RuntimeError, "Restart Slicer"):
                widget._ensureFastSSMDependency()
            packages.pip_ensure.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec("rustcpd"), "rustcpd unavailable")
    def test_native_train_load_and_predict(self):
        self.train()
        model, correction = training.load_model(self.path, self.template, self.sparse)
        cloud = training.sample_cloud(self.template)
        prediction, dense, _ = transfer(cloud, self.template, model, correction, atlas_scale=model["scale"])
        self.assertEqual(dense.shape, self.template.shape)
        self.assertEqual(prediction.shape, self.sparse.shape)
        np.testing.assert_allclose(prediction, self.sparse, atol=.15)

    def test_atlas_export_hands_matched_native_points_to_training(self):
        boundary = fixture.SlicerBoundary()
        namespace = fixture.load_classes(boundary)
        logic = namespace["MorphoWeaveAtlasBuilderLogic"]()
        directory = self.path.parent
        (directory / "specimen.ply").touch()
        (directory / "specimen.mrk.json").touch()
        template = self.template[:4]
        faces = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]]
        models = fixture.group([fixture.polydata(v[:4], faces) for v in self.vertices])
        landmarks = fixture.group([fixture.polydata(v[:4]) for v in self.vertices])
        names = [str(i) for i in range(len(self.vertices))]
        logic.importPaired = lambda *args, **kwargs: (names, models, names, landmarks)
        library = types.SimpleNamespace(MorphoWeaveModelLibraryLogic=types.SimpleNamespace(build_ssm=self.build))
        with mock.patch.dict(sys.modules, {"MorphoWeaveModelLibrary": library}), mock.patch.object(
            training, "train_model"
        ) as train:
            logic.exportDenseLMs(fixture.Node(fixture.polydata(template, faces)), fixture.Node(array=template),
                                 *([str(directory)] * 4), 100, trainFastSSM=True, expected_specimens=names)
        path, vertices, dense, manual, exported, sparse, build = train.call_args.args
        self.assertEqual(Path(path), self.path)
        np.testing.assert_allclose(vertices, manual)
        np.testing.assert_allclose(dense, manual, atol=1e-6)
        np.testing.assert_allclose(exported, template, atol=1e-6)
        np.testing.assert_allclose(sparse, template)
        self.assertIs(build, self.build)


if __name__ == "__main__":
    unittest.main()

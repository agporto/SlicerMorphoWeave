"""Run in a fresh Slicer --testing --no-main-window process with dependencies installed."""
import json
from pathlib import Path
import tempfile
import traceback
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import slicer
import rustcpd
import tiny3d
import vtk
from vtk.util import numpy_support

from MorphoWeaveAtlasBuilder import MorphoWeaveAtlasBuilderLogic
from MorphoWeaveModelLibrary import MorphoWeaveModelLibraryLogic


def surface(builder, name, delta, angle=0):
    sphere = vtk.vtkSphereSource()
    sphere.SetRadius(1.)
    sphere.SetThetaResolution(60)
    sphere.SetPhiResolution(42)
    sphere.Update()
    poly = sphere.GetOutput()
    coords = numpy_support.vtk_to_numpy(poly.GetPoints().GetData()).astype(float)
    x, y, z = coords.T
    radius = 1 + .16*x*y + .24*z*x - .14*x*z*z + .10*np.cos(3*y)*x + .07*delta*(y*y-.5)
    pts = coords * [12., 7., 4.] * radius[:, None]
    pts[:, 0] += 1.8*z*z + delta*y*z*.35
    pts[:, 1] += x*x*1.7 + delta*x*.14
    pts[:, 2] += x*y*1.6 + delta*x*x*.4
    if angle:
        rotation = Rotation.from_rotvec(np.deg2rad(angle) * np.array([.6, 0., .8]))
        pts = pts @ rotation.as_matrix() + [2., -3., 7.]
    poly.GetPoints().SetData(numpy_support.numpy_to_vtk(pts.astype("f4"), deep=True))
    model = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", name)
    model.SetAndObservePolyData(poly)
    marks = builder.numpyToFiducialNode(pts[24::194], name + "_lm")
    return model, marks


def exercise(root):
    assert rustcpd.__version__ == "4.0.0"
    builder = MorphoWeaveAtlasBuilderLogic()
    library = MorphoWeaveModelLibraryLogic()
    atlas, models, labels, dense, db, targets, output, meshes = [
        root / name for name in ("atlas", "models", "labels", "dense", "db", "targets", "out", "meshes")]
    for path in (atlas, models, labels, dense, db, targets, output, meshes):
        path.mkdir()
    template, landmarks = surface(builder, "base", 0)
    builder.saveAtlasOnly(template, landmarks, str(atlas))
    names = []
    for i, delta in enumerate([-1., -.66, -.3, .25, .5, .82, 1.]):
        name = f"shape{i}"
        names.append(name)
        model, manual = surface(builder, name, delta)
        builder._save_node_checked(model, str(models / (name + ".ply")))
        builder._save_node_checked(manual, str(labels / (name + ".mrk.json")))
    truth = {}
    for angle in (0, 30, 120):
        name = f"target{angle}"
        model, manual = surface(builder, name, .125, angle)
        builder._save_node_checked(model, str(targets / (name + ".ply")))
        truth[name] = slicer.util.arrayFromMarkupsControlPoints(manual).copy()

    builder.checkTrainingPairs(str(models), str(labels))
    builder.exportDenseLMs(template, landmarks, str(models), str(labels), str(dense), str(atlas), 500,
                           expected_specimens=names, trainFastSSM=True)
    ok, msg = library.ingestSSMDatabase(
        str(db / "Demo"), str(atlas / "atlas_model.ply"), str(atlas / "atlas_dense_correspondences.mrk.json"),
        str(atlas / "atlas_sparse_landmarks.mrk.json"), str(dense), libraryRootPath=str(db),
        fastSSMPath=str(atlas / "fastssm.npz"))
    assert ok, msg
    ok, msg = library.loadSSMDatabase(str(db / "Demo"))
    assert ok, msg
    widget = slicer.modules.morphoweavelandmarktransfer.widgetRepresentation().self()
    widget.enter()
    assert widget._method() == widget._method(True) == "standard"
    for edit in (widget.singleFastModel, widget.batchFastModel):
        assert Path(edit.currentPath) == db / "Demo" / "fastssm.npz"
    widget.targetModelMultiSelector.currentPath = str(targets)
    widget.landmarkOutputSelector.currentPath = str(output)
    widget.meshOutputSelector.currentPath = str(meshes)
    widget.batchMethod.currentIndex = 3
    widget.saveWarpedMeshesBatchChk.checked = True
    assert widget.applyLandmarkMultiButton.enabled
    widget.onApplyLandmarkMulti()
    assert widget.applyLandmarkMultiButton.enabled
    diagnostics = json.loads((output / "fast_transfer_diagnostics.json").read_text())
    assert {item["target"] for item in diagnostics} == {name + ".ply" for name in truth}
    for name in truth:
        assert (meshes / (name + ".vtp")).stat().st_size
        marks = slicer.util.loadMarkups(str(output / (name + ".mrk.json")))
        prediction = slicer.util.arrayFromMarkupsControlPoints(marks)
        assert np.linalg.norm(prediction - truth[name], axis=1).mean() < .75
        target = slicer.util.loadModel(str(targets / (name + ".ply")))
        parent = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLTransformNode", "parent")
        target.SetAndObserveTransformNodeID(parent.GetID())
        widget.targetModelSelector.setCurrentNode(target)
        widget.singleMethod.currentIndex = 3
        assert widget.fastTransferButton.enabled
        widget.onFastTransfer()
        assert widget.refinedLM.GetTransformNodeID() == parent.GetID()
        np.testing.assert_allclose(slicer.util.arrayFromMarkupsControlPoints(widget.refinedLM), prediction, atol=1e-5)
    for index, name in ((1, "target120"), (2, "target30")):
        widget.targetModelSelector.setCurrentNode(slicer.util.loadModel(str(targets / (name + ".ply"))))
        widget.singleMethod.currentIndex = index
        widget.onFastTransfer()
        points = slicer.util.arrayFromMarkupsControlPoints(widget.refinedLM)
        assert np.linalg.norm(points - truth[name], axis=1).mean() < .75

    original = widget.sourceFiducialSelector.currentNode()
    widget.d2targetModelSelector.setCurrentNode(widget.targetModelSelector.currentNode())
    widget.optimizationBackendCombo.currentIndex = 2
    widget.onOptimize()
    assert "FastPoseEM selected" in widget.diagText.toPlainText()
    assert widget.sourceFiducialSelector.currentNode() == original


def fail(message, *args, **kwargs):
    raise AssertionError(message)


try:
    with tempfile.TemporaryDirectory() as folder, patch.object(slicer.util, "errorDisplay", fail), \
            patch.object(slicer.util, "warningDisplay", fail), patch.object(slicer.util, "confirmOkCancelDisplay", fail):
        exercise(Path(folder))
except Exception:
    traceback.print_exc()
    slicer.util.exit(1)
else:
    print("Fast transfer Slicer integration passed.", flush=True)
    slicer.util.exit(0)

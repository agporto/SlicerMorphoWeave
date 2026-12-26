# FastPoseEM and revised FastSSM

Choose **Landmark Transfer → Single Run** or **Batch** and set **Transfer method**. Both tabs start on **Standard transfer**. The fast methods are designed for complete surfaces. Use standard transfer for fragments. Setting **Target completeness** below 1 blocks the fast methods. A setting of 1 cannot establish that a surface is actually complete.

| Situation | Method | Inputs beyond template and target |
| --- | --- | --- |
| Existing atlas, unknown pose | FastPoseEM + SSM-CPD + TPS | SSM table |
| Trained atlas, similar starting orientation | Revised FastSSM | Matching `fastssm.npz` |
| Trained atlas, uncertain starting orientation | FastPoseEM + revised FastSSM | Matching `fastssm.npz` |

## Train once per atlas

1. In **Atlas Builder**, provide complete training meshes with paired manual landmarks. Use matching specimen stems, the same landmark order and consistent coordinate conventions. Use representative training specimens and reserve separate specimens for validation. The software requires at least three pairs and nonzero shape variation in every training fold.
2. Check **Train revised FastSSM for landmark transfer**. For automatic discovery, also check **Save SSM to Model Library**. Choose **Normalize scale** to estimate isotropic scale, or turn it off for same-unit rigid fits. The companion stores this choice and applies it during prediction.
3. Run Atlas Builder. The training step adds one held-out registration per specimen and fits local regressors. Keep `atlas/fastssm.npz` with its template files. You may turn off **Keep aligned models and landmarks**.
4. Load the saved entry from **Model Library**. Landmark Transfer uses the companion path recorded on the SSM table. If you moved the files or saved the atlas separately, choose the companion directly in the transfer tab. The file contains its own fitted atlas. The selected dense correspondences and sparse landmark coordinates must match the training template in both position and order.

An older SSM can use FastPoseEM with TPS immediately. To obtain learned corrections, rebuild from the paired meshes and manual landmarks with training enabled. The ordinary SSM table contains no local training examples.

## Predict and inspect

Select the original template mesh, dense correspondences and sparse landmarks. In **Single Run**, select a target and click **Run fast landmark transfer**. The predicted landmarks retain template labels and use the target's local frame and parent transform. The scene also contains the fitted dense correspondences, hidden by default.

In **Batch**, select the target and output directories. The trained model loads once for the batch. Each successful case produces a landmark file and an entry in `fast_transfer_diagnostics.json`. **Save warped meshes** exports a TPS visualization driven by the dense fit. The local corrections apply only to sparse predictions, so an exported mesh can differ locally from the corrected landmarks. Smoothing an exported mesh leaves the predictions unchanged.

**Review flagged targets before analysis.** Batch retains their predictions and lists them in the completion warning. Single Run shows a warning and stores diagnostics on both result nodes under `MorphoWeave.FastTransfer`. Check orientation and individual landmarks, especially in symmetric regions. A small surface gap alone does not verify homology. If a roughly oriented run fails, try the global option and inspect the result.

The fast methods bypass the standard template optimization, rigid preview and final projection stages. **Template Optimization → FastPoseEM** separately selects a template shape for the standard workflow. It leaves the shape in the atlas frame.

## Algorithm and controls

- **Sampling** uses deterministic voxel centroids targeting about 2,000 points. The local regressors query original target vertices. All methods use the existing `rustcpd==4.0.0` API.
- **FastPoseEM** starts with 193 rotations. It screens 32 survivors and refines four finalists. The quality measure divides mean fitted-source distance to the sampled target by median target nearest-neighbor spacing. A value above 1 triggers up to four wider 385-rotation searches with different seeds and then the standard search. The lowest gap wins. A remaining gap above 1 sets the review flag.
- **FastPoseEM with TPS** passes the similarity transform to the standard SSM-CPD fit. It honors the existing scaling, PCA-CPD and TPS settings. The fast methods use their own sampling budget and do not require FPFH features.
- **Revised FastSSM** tests the 24 proper PCA axis orientations and refines the three best by rotation-only ICP. It accepts the estimate within 55° of identity and otherwise starts from identity. If the first SSM fit has spacing ratio above 1 or standardized coefficient RMS above 2, it tries six additional starts at ±30° about the coordinate axes and keeps the lowest spacing ratio. This bounded search assumes roughly oriented targets.
- **Combined mode** passes the global rotation into a fresh SSM-CPD fit. FastPoseEM handles the pose retries. Either unresolved global pose or a poor final SSM fit triggers review.
- **Learned corrections** use the 95% PCA variance basis, fixed registration settings, and two parallel regressors with three residual updates each. Neighborhood radii adapt to training error. Both regressors query local vertex distances in a fitted coordinate frame with cloud diagonal 20. Their predictions are averaged and transformed back to the target frame.

During training, each specimen's starting prediction uses a PCA fit from the other folds (up to five folds). All folds share the atlas correspondence construction. This is an internal fitting procedure. For independent accuracy or covariance assessment, exclude evaluation specimens from the entire atlas build, then compare predicted and manual landmarks on those specimens.

## Regression tests

Run `python Testing/run_headless_tests.py --require-native` for the numerical and batch tests. For the integration test, use a fresh 3D Slicer process with the extension and its dependencies installed. Run from the repository root and substitute the executable path for your system.

```bash
/path/to/Slicer --testing --no-main-window --no-splash --python-script "$PWD/Testing/FastTransferSlicer.py"
```

The integration test creates seven synthetic training surfaces and three rotated targets in a temporary directory. It exercises training, Model Library reload, transfer, coordinate frames, mesh export and agreement between single and batch predictions.

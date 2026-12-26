"""Build and validate the self-contained FastSSM companion to an AtlasBuilder atlas."""

import os
import tempfile
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from .FastSSM import AdaptiveRefiner, _model, _normalizer, _points, plain_fit


_FORMAT = 1
_MAX_TPS_ANCHORS = 4096


def sample_cloud(vertices):
    """Deterministic voxel centroids near 2,000 points, in the input coordinate frame."""
    points = _points(vertices, "Surface vertices", minimum=3)
    diagonal = 20 / _normalizer(points)
    if len(points) <= 2000:
        return _points(np.unique(points, axis=0), "Distinct surface vertices", minimum=3)
    offset = points - points.min(axis=0)
    low, high = 0., diagonal * .2
    # The search spans at most 20,480 bins per axis. Use disjoint integer keys.
    for _ in range(12):
        step = (low + high) / 2
        grid = np.floor(offset / step).astype(np.int64)
        _, index, counts = np.unique(grid @ [1, 32768, 32768**2], return_inverse=True, return_counts=True)
        if len(counts) > 2000:
            low = step
        else:
            high = step
    cloud = np.column_stack([np.bincount(index, weights=column) / counts for column in points.T])
    return _points(cloud, "Distinct surface voxels", minimum=3)


def _projection(dense, sparse):
    """3D thin plate spline weights for mapping fitted dense points to sparse starts."""
    # The weights depend only on the common template. Avoid a quadratic solve
    # over every vertex if the user exported a very high resolution atlas.
    _, indices = np.unique(dense, axis=0, return_index=True)
    indices.sort()
    if len(indices) > _MAX_TPS_ANCHORS:
        indices = indices[np.linspace(0, len(indices) - 1, _MAX_TPS_ANCHORS, dtype=int)]
    center, scale = dense.mean(axis=0), _normalizer(dense)
    src, query = (dense[indices] - center) * scale, (sparse - center) * scale
    affine = np.c_[np.ones(len(src)), src]
    if np.linalg.matrix_rank(affine) < 4:
        raise ValueError("FastSSM requires noncoplanar 3D template points.")
    system = np.block([[-cdist(src, src), affine], [affine.T, np.zeros((4, 4))]])
    rhs = np.c_[-cdist(query, src), np.ones(len(query)), query]
    weights = np.zeros((len(query), len(dense)))
    weights[:, indices] = solve(system, rhs.T, assume_a="sym", overwrite_a=True).T[:, :len(src)]
    return weights


def _pca(dense, build_ssm):
    mean, modes, eig, rank = build_ssm(dense, variance_threshold=.95)
    if not rank:
        raise ValueError("Each FastSSM training fold must have some shape variation.")
    return dict(Y=mean, modes=modes.reshape(mean.size, rank), eig=eig, scale=_normalizer(mean))


def train_model(path, vertices, dense, manual, template_dense, template_sparse, build_ssm,
                *, with_scale=True, progress=None):
    """Train from paired, aligned AtlasBuilder outputs using Model Library's PCA."""
    template_dense = _points(template_dense, "Template dense points", minimum=4)
    template_sparse = _points(template_sparse, "Template landmarks")
    n = len(vertices)
    dense, manual = np.asarray(dense, dtype=float), np.asarray(manual, dtype=float)
    if (n < 3 or dense.shape != (n, *template_dense.shape) or manual.shape != (n, *template_sparse.shape)
            or not np.isfinite(dense).all() or not np.isfinite(manual).all()):
        raise ValueError("FastSSM needs at least three paired surfaces, dense point sets and manual landmark sets.")

    if progress:
        progress("FastSSM training • Computing dense-to-sparse TPS weights…")
    project = _projection(template_dense, template_sparse)
    # Estimate training starts across folds. All specimens share the registered
    # template, but a specimen never contributes to the PCA used for its own fit.
    folds = np.arange(n) % min(5, n)
    surfaces = [None] * n
    initial, truth = np.empty_like(manual), np.empty_like(manual)
    done = 0
    for fold in np.unique(folds):
        atlas = _pca(dense[folds != fold], build_ssm)
        for i in np.flatnonzero(folds == fold):
            if progress:
                progress(f"FastSSM training • Held-out registration {done + 1}/{n}…")
            cloud = sample_cloud(vertices[i])
            fitted = plain_fit(cloud, atlas, atlas["scale"] if with_scale else 1., with_scale=with_scale)
            center, scale = cloud.mean(axis=0), _normalizer(cloud)
            surfaces[i] = (vertices[i] - center) * scale
            initial[i] = (project @ fitted - center) * scale
            truth[i] = (manual[i] - center) * scale
            done += 1
    if progress:
        progress("FastSSM training • Fitting local corrections and final atlas…")
    refiner = AdaptiveRefiner.fit(surfaces, initial, truth)
    deployment = _pca(dense, build_ssm)
    # Publish only a complete, readable generation. All model arrays are numeric.
    path = Path(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / "fastssm.npz"
        np.savez_compressed(staged, format_version=_FORMAT, training_count=n, with_scale=with_scale,
                            template_dense=template_dense, template_sparse=template_sparse,
                            proj=project, **deployment, **refiner.to_arrays())
        load_model(staged, template_dense, template_sparse)
        os.replace(staged, path)
    if progress:
        progress("Saved trained landmark transfer model to atlas/fastssm.npz")


def load_model(path, template_dense, template_sparse):
    """Read a numeric companion, checking the selected template and point order."""
    with np.load(path, allow_pickle=False) as data:
        required = ("format_version", "template_dense", "template_sparse", "Y", "modes", "eig", "proj", "with_scale")
        if any(key not in data for key in required) or not np.array_equal(data["format_version"], _FORMAT):
            raise ValueError("Select a supported fastssm.npz trained in AtlasBuilder.")
        for key, selected in (("template_dense", template_dense), ("template_sparse", template_sparse)):
            expected = _points(data[key], key)
            current = _points(selected, key)
            # Allow round-off from float32 MRML points and JSON serialization.
            tolerance = 1e-6 * np.linalg.norm(np.ptp(expected, axis=0))
            if expected.shape != current.shape or not np.allclose(expected, current, rtol=2e-7, atol=tolerance):
                raise ValueError(f"FastSSM {key} coordinates or point order differ from the selected atlas.")
        atlas = {key: np.asarray(data[key], dtype=float) for key in ("Y", "modes", "eig", "proj")}
        mean, _, _ = _model(atlas, 1.)
        atlas["scale"] = _normalizer(mean)
        atlas["with_scale"] = bool(data["with_scale"].item())
        refiner = AdaptiveRefiner.from_arrays(data)
        if (len(mean) != len(template_dense) or atlas["proj"].shape != (len(template_sparse), len(mean))
                or not np.isfinite(atlas["proj"]).all() or len(data["b0_0_2"]) != len(template_sparse)):
            raise ValueError("FastSSM model dimensions do not agree with the selected atlas.")
    return atlas, refiner

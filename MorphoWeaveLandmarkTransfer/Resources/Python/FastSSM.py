"""FastSSM registration and landmark refinement, independent of the Slicer UI."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def _points(values, name, minimum=1):
    points = np.asarray(values, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < minimum
            or not np.isfinite(points).all()):
        raise ValueError(f"{name} must contain at least {minimum} finite XYZ points.")
    return points


def _grid():
    axis = np.linspace(-1, 1, 7)
    cube = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    ball = cube[np.linalg.norm(cube, axis=1) <= 1.01]
    return np.vstack([ball * r for r in (0.22, 0.50, 1.0)])


_GRID = _grid()
_BRANCHES = ((7.0, 1.0, 3.0, 1.0), (5.0, 0.6, 2.6, 2.0))
_RIDGE = (0.25, 0.50, 0.75)


def _tree(vertices):
    if isinstance(vertices, cKDTree):
        if vertices.m != 3 or vertices.n == 0:
            raise ValueError("Expected a nonempty 3D vertex tree.")
        return vertices
    return cKDTree(_points(vertices, "Surface vertices"))


def _features(tree, centers, radius):
    return tree.query(centers[:, None, :] + radius * _GRID)[0]


def _ridge(features, offsets, strength):
    """Fit one XYZ ridge regression per landmark and return leave-one-out residuals."""
    mean = features.mean(0)
    bias = offsets.mean(0)
    x = (features - mean).transpose(1, 0, 2)
    y = (offsets - bias).transpose(1, 0, 2)
    n = len(features)
    gram = x @ x.transpose(0, 2, 1)
    penalty = np.maximum(strength * np.trace(gram, axis1=1, axis2=2) / n, 1e-12)
    system = gram + penalty[:, None, None] * np.eye(n)
    # One factorization per landmark yields both coefficients and the hat matrix.
    solution = np.linalg.solve(system, np.concatenate((y, gram), axis=2))
    weights = x.transpose(0, 2, 1) @ solution[:, :, :3]
    hat = solution[:, :, 3:] + 1 / n
    actual = offsets.transpose(1, 0, 2)
    leverage = np.diagonal(hat, axis1=1, axis2=2)[:, :, None]
    residual = (actual - hat @ actual) / (1 - leverage)
    return (mean, weights, bias), residual.transpose(1, 0, 2)


@dataclass
class AdaptiveRefiner:
    """Two learned branches in an atlas-oriented frame with cloud diagonal 20."""

    branches: tuple
    last_step: float = 1.0

    @classmethod
    def fit(cls, vertices, heldout_ssm, manual):
        initial = np.asarray(heldout_ssm, dtype=float)
        reference = np.asarray(manual, dtype=float)
        if (initial.shape != reference.shape or initial.ndim != 3 or not initial.shape[1]
                or initial.shape[2] != 3 or len(initial) < 3 or len(initial) != len(vertices)
                or not np.isfinite(initial).all() or not np.isfinite(reference).all()):
            raise ValueError("Expected at least three paired surfaces and finite N x L x 3 landmarks.")
        trees = [_tree(v) for v in vertices]
        branches = []
        for factor, lower, upper, penalty in _BRANCHES:
            residual = reference - initial
            stages = []
            for strength in _RIDGE:
                error = np.median(np.linalg.norm(residual, axis=2))
                radius = np.clip(factor * error, lower, upper)
                features = np.stack([_features(tree, x, radius)
                                     for tree, x in zip(trees, reference - residual)])
                params, residual = _ridge(features, residual, strength * penalty)
                stages.append((*params, radius))
            branches.append(tuple(stages))
        return cls(tuple(branches))

    def predict(self, vertices, initial):
        start = _points(initial, "Initial landmarks")
        if start.shape != self.branches[0][0][2].shape:
            raise ValueError("Initial landmarks must match the trained FastSSM landmark count.")
        tree = _tree(vertices)
        predictions = []
        for stages in self.branches:
            x = start.copy()
            for index, (mean, weights, bias, radius) in enumerate(stages):
                features = _features(tree, x, radius)
                change = np.einsum("lf,lfd->ld", features - mean, weights) + bias
                x += change * (self.last_step if index == len(stages) - 1 else 1.0)
            predictions.append(x)
        return np.mean(predictions, axis=0)

    def to_arrays(self):
        arrays = {f"b{i}_{j}_{k}": value for i, branch in enumerate(self.branches)
                  for j, stage in enumerate(branch) for k, value in enumerate(stage)}
        return dict(arrays, count=len(self.branches), last_step=self.last_step)

    @classmethod
    def from_arrays(cls, data):
        def read(key, shape):
            if key not in data:
                raise ValueError(f"Missing FastSSM parameter {key}.")
            value = np.asarray(data[key], dtype=float)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid FastSSM parameter {key}.")
            return value

        if read("count", ()) != len(_BRANCHES):
            raise ValueError("Expected two FastSSM branches.")
        last_step = float(read("last_step", ()))
        if "b0_0_2" not in data:
            raise ValueError("Missing FastSSM landmark offsets.")
        count = len(_points(data["b0_0_2"], "FastSSM landmark offsets"))
        branches = []
        for i in range(len(_BRANCHES)):
            stages = []
            for j in range(len(_RIDGE)):
                prefix = f"b{i}_{j}_"
                mean = read(prefix + "0", (count, len(_GRID)))
                weights = read(prefix + "1", (count, len(_GRID), 3))
                bias = read(prefix + "2", (count, 3))
                radius = float(read(prefix + "3", ()))
                if radius <= 0:
                    raise ValueError("Invalid FastSSM query radius.")
                stages.append((mean, weights, bias, radius))
            branches.append(tuple(stages))
        return cls(tuple(branches), last_step)

    def save(self, path):
        np.savez_compressed(path, **self.to_arrays())

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls.from_arrays(data)


def _unit_shape(points):
    centered = points - points.mean(0)
    radius = np.sqrt(np.square(centered).sum() / len(points))
    if radius <= 0:
        raise ValueError("Expected a nonzero cloud radius.")
    return centered / radius


def _axes(points):
    _, axes = np.linalg.eigh(points.T @ points)
    axes[:, 0] *= np.sign(np.linalg.det(axes))
    return axes


def _orientation(cloud, mean):
    """Refine the three best proper PCA axis permutations by rotation-only ICP."""
    x, a = _unit_shape(cloud), _unit_shape(mean)
    tree = cKDTree(x)
    rotations = _axes(a) @ Rotation.create_group("O").as_matrix() @ _axes(x).T
    cost = tree.query(a @ rotations)[0].mean(axis=1)
    candidates = rotations[np.argsort(cost)[:3]]
    for _ in range(10):
        indices = tree.query(a @ candidates)[1]
        u, _, vt = np.linalg.svd(a.T @ x[indices])
        u[:, :, -1] *= np.sign(np.linalg.det(u @ vt))[:, None]
        candidates = u @ vt
    score = tree.query(a @ candidates)[0].mean(axis=1)
    return candidates[np.argmin(score)]


def _normalizer(points):
    diagonal = np.linalg.norm(np.ptp(points, axis=0))
    if not np.isfinite(diagonal) or diagonal <= 0:
        raise ValueError("Expected a finite, nonzero registration cloud diagonal.")
    return 20 / diagonal


def _model(atlas, atlas_scale):
    mean = _points(atlas["Y"], "Atlas mean", minimum=3)
    modes = np.asarray(atlas["modes"], dtype=float)
    eig = np.asarray(atlas["eig"], dtype=float).ravel()
    if (not len(eig) or modes.shape != (mean.size, len(eig))
            or not np.isfinite(modes).all() or not np.isfinite(eig).all() or np.any(eig <= 0)):
        raise ValueError("Expected finite point-major atlas modes with one positive variance each.")
    if not np.isfinite(atlas_scale) or atlas_scale <= 0:
        raise ValueError("Expected a positive finite atlas scale.")
    return mean, modes, eig


def _register(target, model, atlas_scale, h, with_scale):
    import rustcpd

    mean, modes, eig = model
    # Fixed-scale registration needs the same unit conversion on both shapes.
    scale = atlas_scale if with_scale else atlas_scale * h
    result = rustcpd.register_atlas(
        target, mean * scale, modes * scale, eig,
        lambda_regularization=1.0, outlier_weight=0.1, tolerance=1e-6,
        max_iterations=250, with_scale=with_scale, normalize=True,
        optimize_similarity=True, k=10, kdtree_radius_scale=10.0, parallel=False,
    )
    if not np.isfinite(result.points).all() or not np.isfinite(result.coefficients).all():
        raise ValueError("FastSSM registration produced nonfinite values.")
    return result


def plain_fit(cloud, atlas, atlas_scale=1.0, with_scale=True):
    """Fit the training SSM once and return dense correspondences in the input frame."""
    x = _points(cloud, "Registration cloud", minimum=3)
    center, h = x.mean(0), _normalizer(x)
    fit = _register((x - center) * h, _model(atlas, atlas_scale), atlas_scale, h, with_scale)
    return fit.points / h + center


def transfer(cloud, vertices, atlas, refiner, atlas_scale=1.0, *, pose_rotation=None, with_scale=True):
    """Return refined landmarks, dense SSM points in target coordinates and fit diagnostics.

    Supply the row rotation from FastPoseEM (fit.rotation.T) for global recovery.
    Otherwise use a bounded orientation estimate and conditional extra starts.
    """
    x = _points(cloud, "Registration cloud", minimum=3)
    v = _points(vertices, "Surface vertices")
    model = _model(atlas, atlas_scale)
    mean, _, eig = model
    project = np.asarray(atlas["proj"], dtype=float)
    if project.ndim != 2 or project.shape[1] != len(mean) or not np.isfinite(project).all():
        raise ValueError("Expected finite projection weights from dense atlas points to landmarks.")

    coarse_used = False
    if pose_rotation is None:
        pose = _orientation(x, mean)
        coarse_used = bool(np.trace(pose) >= 1 + 2 * np.cos(np.deg2rad(55)))
        if not coarse_used:
            pose = np.eye(3)
    else:
        pose = np.asarray(pose_rotation, dtype=float)
        if (pose.shape != (3, 3) or not np.allclose(pose @ pose.T, np.eye(3), atol=1e-6)
                or np.linalg.det(pose) <= 0):
            raise ValueError("Expected a proper 3D pose rotation.")

    center = x.mean(0)
    aligned = (x - center) @ pose.T
    h = _normalizer(aligned)
    target = aligned * h
    tree = cKDTree(target)
    spacing = np.median(tree.query(target, k=2)[0][:, 1])
    if spacing <= 0:
        raise ValueError("Registration cloud must have positive median nearest-neighbor spacing.")

    def attempt(rotation):
        fit = _register(target @ rotation.T, model, atlas_scale, h, with_scale)
        gap = tree.query(fit.points @ rotation)[0].mean() / spacing
        rms = np.sqrt(np.mean(np.square(fit.coefficients.ravel()) / eig))
        return gap, rms, fit, rotation

    best = attempt(np.eye(3))
    first_gap, first_rms = best[:2]
    retry = pose_rotation is None and (first_rms > 2 or first_gap > 1)
    if retry:
        for axis in np.vstack((np.eye(3), -np.eye(3))):
            candidate = attempt(Rotation.from_rotvec(axis * np.pi / 6).as_matrix())
            if candidate[0] < best[0]:
                best = candidate

    gap, rms, fit, rotation = best
    to_target = rotation @ pose
    dense = fit.points @ to_target / h + center
    # The feature grid follows the fitted SSM orientation, even after a retry.
    frame = fit.rotation @ to_target
    scale = _normalizer((x - center) @ frame.T)
    start = (project @ fit.points) @ fit.rotation.T * (scale / h)
    refined = refiner.predict((v - center) @ frame.T * scale, start)
    landmarks = refined @ frame / scale + center
    diagnostics = dict(
        retried=bool(retry), coarse_used=coarse_used,
        spacing_ratio=float(first_gap), coefficient_rms=float(first_rms),
        final_spacing_ratio=float(gap), final_coefficient_rms=float(rms),
        review=bool(rms > 2 or gap > 1),
    )
    return landmarks, dense, diagnostics

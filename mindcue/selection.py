"""Select views by target coverage, then add at most one connection to the core."""

import math

import numpy as np

from .poses import invert_se3


def _sparse_points(geometry):
    """Unproject a confidence-filtered lattice from each input."""
    depth = geometry["depth"]
    depth_conf = geometry["depth_conf"]
    intrinsics = geometry["intrinsics"]
    extrinsics_w2c = geometry["extrinsics_w2c"]
    samples_per_axis = 64
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if depth_conf.ndim == 4 and depth_conf.shape[-1] == 1:
        depth_conf = depth_conf[..., 0]
    if depth.shape[0] != 10 or depth_conf.shape != depth.shape:
        raise ValueError(f"Unexpected VGGT depth shapes: {depth.shape}, {depth_conf.shape}")
    H, W = depth.shape[-2:]
    ys = np.linspace(0, H - 1, min(samples_per_axis, H)).round().astype(int)
    xs = np.linspace(0, W - 1, min(samples_per_axis, W)).round().astype(int)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    per_view_points = []
    for view in range(10):
        z = depth[view, yy, xx].astype(np.float64)
        confidence = depth_conf[view, yy, xx].astype(np.float64)
        finite_conf = confidence[np.isfinite(confidence)]
        threshold = float(np.median(finite_conf)) if len(finite_conf) else np.inf
        keep = np.isfinite(z) & (z > 1e-6) & np.isfinite(confidence) & (confidence >= threshold)
        if np.count_nonzero(keep) < 32:
            keep = np.isfinite(z) & (z > 1e-6) & np.isfinite(confidence)
        u = xx[keep].astype(np.float64)
        v = yy[keep].astype(np.float64)
        z = z[keep]
        K = intrinsics[view]
        cam = np.stack(
            [
                (u - K[0, 2]) * z / K[0, 0],
                (v - K[1, 2]) * z / K[1, 1],
                z,
            ],
            axis=1,
        )
        c2w = invert_se3(extrinsics_w2c[view])
        world = cam @ c2w[:3, :3].T + c2w[:3, 3]
        per_view_points.append(world)
    return per_view_points


def _project(points, target, shape, grid):
    height, width = shape
    homogeneous = np.column_stack((points, np.ones(len(points))))
    camera = homogeneous @ target.w2c.T
    z = camera[:, 2]
    K = target.K
    u = K[0, 0] * camera[:, 0] / np.maximum(z, 1e-8) + K[0, 2]
    v = K[1, 1] * camera[:, 1] / np.maximum(z, 1e-8) + K[1, 2]
    valid = (z > 1e-6) & np.isfinite(z) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    x = np.floor(u[valid] / width * grid).astype(int)
    y = np.floor(v[valid] / height * grid).astype(int)
    return y * grid + x, z[valid]


def _coverage(points, target, shape, grid=32):
    """A cell is visible from a view if its depth agrees with the nearest surface."""
    projected = [_project(view, target, shape, grid) for view in points]
    nearest = np.full(grid * grid, np.inf)
    for cells, depth in projected:
        np.minimum.at(nearest, cells, depth)
    limit = nearest + np.maximum(0.02, 0.04 * nearest)
    return [set(cells[depth <= limit[cells]]) for cells, depth in projected]


def _semantic_support(points, target, shape):
    """Use target object coverage to break ties between equally strong connections."""
    if not len(target.target_points):
        return [0.0] * len(points)
    grid = 64
    cells, _ = _project(target.target_points, target, shape, grid)
    mask = np.zeros((grid, grid), dtype=bool)
    mask.flat[cells] = True
    padded = np.pad(mask, 1)
    region = np.lib.stride_tricks.sliding_window_view(padded, (3, 3)).any(axis=(-1, -2))
    region_cells = set(np.flatnonzero(region))
    overlap = [c & region_cells for c in _coverage(points, target, shape, grid)]
    total = len(set().union(*overlap))
    return [len(c) / total if total >= 8 else 0.0 for c in overlap]


def _directed_scene_overlap(
    source_points: np.ndarray,
    target_index: int,
    geometry: dict,
) -> tuple[float, int]:
    """Reproject one view's sparse VGGT surface into another view."""
    points = np.asarray(source_points, dtype=np.float64).reshape(-1, 3)
    if not len(points):
        return 0.0, 0
    extrinsic = np.asarray(geometry["extrinsics_w2c"][target_index], dtype=np.float64)
    intrinsic = np.asarray(geometry["intrinsics"][target_index], dtype=np.float64)
    depth = np.asarray(geometry["depth"][target_index])
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    height, width = depth.shape[-2:]
    camera = points @ extrinsic[:, :3].T + extrinsic[:, 3]
    z = camera[:, 2]
    u = intrinsic[0, 0] * camera[:, 0] / np.maximum(z, 1e-8) + intrinsic[0, 2]
    v = intrinsic[1, 1] * camera[:, 1] / np.maximum(z, 1e-8) + intrinsic[1, 2]
    px = np.rint(u).astype(np.int64)
    py = np.rint(v).astype(np.int64)
    inside = (
        np.isfinite(z)
        & (z > 1e-6)
        & np.isfinite(u)
        & np.isfinite(v)
        & (px >= 0)
        & (px < width)
        & (py >= 0)
        & (py < height)
    )
    indices = np.flatnonzero(inside)
    if not len(indices):
        return 0.0, 0
    observed = depth[py[indices], px[indices]].astype(np.float64)
    predicted = z[indices]
    finite = np.isfinite(observed) & (observed > 1e-6)
    tolerance = np.maximum(0.03, 0.08 * np.maximum(observed, predicted))
    matched = finite & (np.abs(observed - predicted) <= tolerance)
    count = int(np.count_nonzero(matched))
    return float(count / len(points)), count


def _scene_pair_redundancy(
    left_index: int,
    right_index: int,
    per_view_points: list[np.ndarray],
    geometry: dict,
) -> tuple[float, float]:
    """Estimate symmetric and directed overlaps between two inputs."""
    left_to_right, left_count = _directed_scene_overlap(
        per_view_points[left_index], right_index, geometry
    )
    right_to_left, right_count = _directed_scene_overlap(
        per_view_points[right_index], left_index, geometry
    )
    shared = 0.5 * (left_count + right_count)
    total = len(per_view_points[left_index]) + len(per_view_points[right_index]) - shared
    iou = shared / total if total > 0 else 0.0
    return float(iou), float(max(left_to_right, right_to_left))


def _reliable_coverage(coverage, index, total):
    others = set().union(*(c for i, c in enumerate(coverage) if i != index))
    shared = len(coverage[index] & others)
    unique = len(coverage[index]) - shared
    return shared / total + min(unique / total, 0.05)


def select_views(geometry, target, core, *, anchored):
    """Return an ordered subset of input indices that preserves the full core."""
    points = _sparse_points(geometry)
    shape = geometry["depth"].shape[1:3]
    coverage = _coverage(points, target, shape)
    total = len(set().union(*coverage))
    if not total:
        return sorted(core)
    scores = {
        i: _reliable_coverage(coverage, i, total) for i in range(len(points)) if i not in core
    }
    keep = set(core) | {i for i, score in scores.items() if score + 1e-12 >= 0.20}
    if not anchored:
        return sorted(keep)

    covered = set().union(*(coverage[i] for i in keep))
    connections = []
    for i, score in scores.items():
        if i in keep or score + 1e-12 < 0.02:
            continue
        pairs = {j: _scene_pair_redundancy(i, j, points, geometry) for j in keep}
        if any(iou > 0.55 + 1e-12 or overlap > 0.75 + 1e-12 for iou, overlap in pairs.values()):
            continue
        connection = math.sqrt(score * max(pairs[j][1] for j in core))
        if connection + 1e-12 >= 0.18:
            connections.append((connection, score, i))
    if connections:
        semantic = (
            _semantic_support(points, target, shape)
            if len(connections) > 1
            else [0.0] * len(points)
        )

        def rank(item):
            connection, score, i = item
            return connection, score, semantic[i], len(coverage[i] - covered), -i

        keep.add(max(connections, key=rank)[2])
    return sorted(keep)

"""Predict the target camera from a query and its input views."""

import math
from dataclasses import dataclass, field

import numpy as np

from .instructions import TaskSpec
from .poses import (
    axis_angle,
    camera_roll_radians,
    invert_se3,
    look_at_c2w,
    look_at_preserve_roll_c2w,
    median_camera_baseline,
    normalize,
    robust_world_up,
)


@dataclass
class TargetCamera:
    c2w: np.ndarray
    K: np.ndarray
    target_points: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))

    @property
    def w2c(self):
        return invert_se3(self.c2w)[:3]


def _move(anchor, up, actions, scale):
    """Apply each translation in the heading established by the preceding turns."""
    pose = anchor.copy()
    for action in actions:
        if action.kind == "turn":
            angle = -action.value if action.direction == "right" else action.value
            pose[:3, :3] = axis_angle(up, math.radians(angle)) @ pose[:3, :3]
        else:
            forward = pose[:3, 2]
            forward = normalize(forward - up * float(forward @ up))
            right = normalize(np.cross(forward, up))
            direction = {"forward": forward, "backward": -forward, "right": right, "left": -right}
            pose[:3, 3] += direction[action.direction] * (action.value / scale)
    return pose


def _clusters(observations, scene_scale):
    """Group nearby instances across views, with at most one mask per view."""
    threshold = max(0.04, 0.16 * max(scene_scale, 0.1))
    ordered = sorted(observations, key=lambda o: (not o["is_core"], o["view_index"], -o["score"]))
    clusters = []
    for obs in ordered:
        center = np.asarray(obs["centroid_world"])
        compatible = []
        for index, cluster in enumerate(clusters):
            if any(other["view_index"] == obs["view_index"] for other in cluster):
                continue
            distances = [np.linalg.norm(center - other["centroid_world"]) for other in cluster]
            if max(distances) <= threshold:
                compatible.append((np.mean(distances), index))
        if compatible:
            clusters[min(compatible)[1]].append(obs)
        else:
            clusters.append([obs])
    return clusters


def _quality(obs):
    area = min(1.0, 12.0 * obs["area_fraction"])
    central = max(0.0, 1.0 - obs["center_distance"])
    return obs["score"] * (0.45 + 0.35 * area + 0.20 * central)


@dataclass
class _Object:
    index: int
    center: np.ndarray
    points: np.ndarray
    confidence: float
    support: dict[int, float]


def _fuse(index, cluster, *, anchored=False):
    centers = np.array([o["centroid_world"] for o in cluster])
    weights = [
        max(0.001, o["score"]) * (1.0 if anchored or o["is_core"] else 0.35) for o in cluster
    ]
    core = [o for o in cluster if o["is_core"]]
    confidence = min(1.0, 0.25 + 0.16 * len(core) + 0.12 * min(sum(o["score"] for o in core), 2.0))
    return _Object(
        index,
        np.average(centers, weights=weights, axis=0),
        np.concatenate([o["sample_points_world"] for o in cluster]),
        confidence,
        {o["view_index"]: _quality(o) for o in cluster},
    )


def _rank(cluster):
    core = [o["score"] for o in cluster if o["is_core"]]
    extra = [o["score"] for o in cluster if not o["is_core"]]
    centers = np.array([o["centroid_world"] for o in cluster])
    spread = np.mean(np.linalg.norm(centers - np.median(centers, axis=0), axis=1))
    return len(core), sum(core), -spread, len(cluster), sum(extra)


def _candidates(clusters, limit):
    ranked = sorted(enumerate(clusters), key=lambda pair: _rank(pair[1]), reverse=True)
    return [_fuse(i, c) for i, c in ranked[:limit] if any(o["is_core"] for o in c)]


def _point_in_camera(c2w: np.ndarray, point_world: np.ndarray) -> np.ndarray:
    homogeneous = np.concatenate(
        [np.asarray(point_world, dtype=np.float64), np.ones(1, dtype=np.float64)]
    )
    return invert_se3(c2w)[:3] @ homogeneous


def _project_normalized(
    c2w: np.ndarray, K: np.ndarray, point_world: np.ndarray
) -> tuple[float, float, float, bool]:
    camera = _point_in_camera(c2w, point_world)
    z = float(camera[2])
    if not np.isfinite(z) or z <= 1e-7:
        return 0.0, 0.0, z, False
    u = float(K[0, 0] * camera[0] / z + K[0, 2])
    v = float(K[1, 1] * camera[1] / z + K[1, 2])
    nx = (u - float(K[0, 2])) / max(float(K[0, 2]), 1.0)
    ny = (v - float(K[1, 2])) / max(float(K[1, 2]), 1.0)
    visible = abs(nx) <= 0.98 and abs(ny) <= 0.98
    return nx, ny, z, visible


def _signed_soft(value: float, scale: float) -> float:
    return float(0.5 + 0.5 * math.tanh(value / max(scale, 1e-6)))


def _relation_score(
    relation: str,
    target_center: np.ndarray,
    reference_center: np.ndarray,
    pose_c2w: np.ndarray,
    K: np.ndarray,
    world_up: np.ndarray,
    scene_scale: float,
) -> float:
    nx, _, reference_z, visible = _project_normalized(pose_c2w, K, reference_center)
    _, _, target_z, _ = _project_normalized(pose_c2w, K, target_center)
    spatial = 0.5
    if relation == "to the left of":
        # Target is centered; reference must lie to camera-right.
        spatial = _signed_soft(nx, 0.12)
    elif relation == "to the right of":
        spatial = _signed_soft(-nx, 0.12)
    elif relation == "in front of":
        spatial = _signed_soft(reference_z - target_z, 0.12 * scene_scale)
    elif relation == "behind":
        spatial = _signed_soft(target_z - reference_z, 0.12 * scene_scale)
    elif relation == "above":
        vertical = float((target_center - reference_center) @ world_up)
        spatial = _signed_soft(vertical, 0.10 * scene_scale)
    elif relation in {"below", "under"}:
        vertical = float((reference_center - target_center) @ world_up)
        spatial = _signed_soft(vertical, 0.10 * scene_scale)
    elif relation == "on":
        vertical = float((target_center - reference_center) @ world_up)
        horizontal_vector = target_center - reference_center - vertical * world_up
        horizontal = float(np.linalg.norm(horizontal_vector))
        above = _signed_soft(vertical + 0.03 * scene_scale, 0.10 * scene_scale)
        proximity = math.exp(-horizontal / max(0.65 * scene_scale, 1e-6))
        spatial = 0.55 * above + 0.45 * proximity
    elif relation in {"near", "next to", "beside"}:
        distance = float(np.linalg.norm(target_center - reference_center))
        spatial = math.exp(-distance / max(0.7 * scene_scale, 1e-6))
    visibility = 1.0 if visible else 0.0
    return spatial * (0.35 + 0.65 * visibility)


def _anchored(clusters, anchor, K, up, spec):
    orbit = spec.task == "anchor_guided_relative_repositioning"
    if not clusters:
        return None
    if orbit:
        matches = [(o, i) for i, c in enumerate(clusters) for o in c if o["view_index"] == 0]
        if matches:
            _, i = min(
                matches,
                key=lambda pair: (
                    pair[0]["center_distance"],
                    -pair[0]["score"],
                    pair[0]["instance_index"],
                ),
            )
            obj = _fuse(i, clusters[i], anchored=True)
        else:
            # If the anchor mask is missing, project core objects into the anchor.
            projected = []
            for candidate in _candidates(clusters, 8):
                x, y, z, _ = _project_normalized(anchor, K, candidate.center)
                if z > 0 and math.hypot(x, y) <= 0.55:
                    projected.append((math.hypot(x, y), candidate))
            if not projected:
                return None
            obj = min(projected, key=lambda pair: pair[0])[1]
    else:
        cluster = max(clusters, key=_rank)
        if not any(o["is_core"] for o in cluster):
            return None
        obj = _fuse(0, cluster, anchored=True)

    center = anchor[:3, 3]
    if orbit:
        angle = spec.orbit_degrees if spec.orbit_direction == "right" else -spec.orbit_degrees
        center = obj.center + axis_angle(up, math.radians(angle)) @ (center - obj.center)
    pose = look_at_preserve_roll_c2w(center, obj.center, up, camera_roll_radians(anchor, up))
    return TargetCamera(pose, K, obj.points)


def _localize_object(objects, poses, intrinsics, up, baseline, spec, scale):
    """Place candidate cameras along observed rays at the requested metric distance."""
    target, *relations = spec.queries
    if any(not objects[q.text] for q in spec.queries):
        return None
    distance = (
        spec.requested_distance_m / scale if spec.requested_distance_m is not None else baseline
    )
    options = []
    for index, obj in enumerate(objects[target.text]):
        for view, (source, K) in enumerate(zip(poses, intrinsics)):
            ray = source[:3, 3] - obj.center
            if np.linalg.norm(ray) < 1e-7:
                continue
            center = obj.center + distance * normalize(ray)
            try:
                pose = look_at_c2w(center, obj.center, up)
            except ValueError:
                continue
            x, y, _, visible = _project_normalized(source, K, obj.center)
            centering = math.exp(-0.5 * (math.hypot(x, y) / 0.60) ** 2) if visible else 0.0
            scores = []
            points = [obj.points]
            for query in relations:
                matches = []
                for other in objects[query.text]:
                    raw = _relation_score(
                        query.relation, obj.center, other.center, pose, K, up, baseline
                    )
                    observed = other.support.get(view, 0.0)
                    score = 0.82 * raw + 0.10 * other.confidence + 0.08 * observed
                    matches.append(((score, observed, -other.index), raw, other.points))
                _, raw, support_points = max(matches, key=lambda match: match[0])
                scores.append(raw)
                points.append(support_points)
            consistency = np.mean(scores) if scores else 1.0
            proximity = math.exp(-np.linalg.norm(source[:3, 3] - center) / max(baseline, 1e-6))
            total = 0.30 * obj.confidence + 0.68 * consistency + 0.02 * proximity
            rank = (total, obj.support.get(view, 0), centering, -view, -index)
            options.append((rank, pose, K, points))
    return _best(options)


def _constraint(pose, K, center, query, baseline):
    if query.role == "location":
        distance = np.linalg.norm(pose[:3, 3] - center)
        return math.exp(-distance / max(2.0 * baseline, 1e-6))
    if query.role == "camera_side":
        point = _point_in_camera(pose, center)
        lateral = point[0] / max(np.linalg.norm(point[[0, 2]]), 1e-6)
        return _signed_soft(-lateral if query.relation == "left" else lateral, 0.12)
    x, _, _, visible = _project_normalized(pose, K, center)
    return _signed_soft(-x if query.relation == "left" else x, 0.12) * (1.0 if visible else 0.15)


def _localize_view(objects, observations, poses, intrinsics, up, baseline, spec):
    """Face the named object from a camera position where it was observed."""
    facing = next(q for q in spec.queries if q.role == "facing")
    constraints = [q for q in spec.queries if q.role != "facing" and objects[q.text]]
    options = []
    for obj in objects[facing.text]:
        for view, observed in sorted(obj.support.items()):
            K = intrinsics[view]
            try:
                pose = look_at_c2w(poses[view, :3, 3], obj.center, up)
            except ValueError:
                continue
            x, y, _, visible = _project_normalized(pose, K, obj.center)
            centering = math.exp(-0.5 * (math.hypot(x, y) / 0.55) ** 2) if visible else 0.0
            scores = []
            points = [obj.points]
            for query in constraints:
                matches = []
                for other in objects[query.text]:
                    raw = _constraint(pose, K, other.center, query, baseline)
                    support = other.support.get(view, 0)
                    score = 0.82 * raw + 0.12 * other.confidence + 0.06 * support
                    matches.append(((score, support, -other.index), raw, other.points))
                _, raw, support_points = max(matches, key=lambda match: match[0])
                scores.append(raw)
                if query.role == "view_region":
                    points.append(support_points)
            consistency = np.mean(scores) if scores else 1.0
            quality = max(_quality(o) for o in observations if o["view_index"] == view)
            total = 0.52 * centering + 0.38 * consistency + 0.10 * max(observed, 0.35 * quality)
            options.append(((total, observed, -view, -obj.index), pose, K, points))
    return _best(options)


def _best(options):
    if not options:
        return None
    _, pose, K, points = max(options, key=lambda option: option[0])
    return TargetCamera(pose, K, np.concatenate(points))


def predict_camera(spec: TaskSpec, geometry, observations):
    poses = np.stack([invert_se3(matrix) for matrix in geometry["extrinsics_w2c"]])
    intrinsics = np.asarray(geometry["intrinsics"], dtype=np.float64)
    scale = geometry["scale"]
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a positive metric scale")
    up = robust_world_up(poses)
    if spec.actions:
        return TargetCamera(_move(poses[0], up, spec.actions, scale), intrinsics[0])

    baseline = median_camera_baseline(poses)
    clusters = {
        q.text: _clusters([o for o in observations if o["query"] == q.text], baseline)
        for q in spec.queries
    }
    if spec.task == "obj_loc":
        objects = {name: _candidates(groups, 8) for name, groups in clusters.items()}
        camera = _localize_object(objects, poses, intrinsics, up, baseline, spec, scale)
    elif spec.task == "view_localization":
        objects = {name: _candidates(groups, 10) for name, groups in clusters.items()}
        camera = _localize_view(objects, observations, poses, intrinsics, up, baseline, spec)
    else:
        camera = _anchored(clusters[spec.queries[0].text], poses[0], intrinsics[0], up, spec)
    return camera or TargetCamera(poses[0], intrinsics[0])

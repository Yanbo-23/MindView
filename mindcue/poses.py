"""Rigid transforms in the predicted scene coordinate system."""

import math

import numpy as np


def invert_se3(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape == (3, 4):
        full = np.eye(4, dtype=np.float64)
        full[:3] = matrix
    elif matrix.shape == (4, 4):
        full = matrix
    else:
        raise ValueError(f"SE3 matrix must be 3x4 or 4x4, got {matrix.shape}")
    R = full[:3, :3]
    t = full[:3, 3]
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = R.T
    result[:3, 3] = -R.T @ t
    return result


def normalize(vector: np.ndarray, *, eps: float = 1e-9) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm < eps:
        raise ValueError("Cannot normalize degenerate vector")
    return vector / norm


def axis_angle(axis: np.ndarray, angle_radians: float) -> np.ndarray:
    axis = normalize(axis)
    x, y, z = axis
    c = math.cos(angle_radians)
    s = math.sin(angle_radians)
    C = 1.0 - c
    return np.array(
        [
            [x * x * C + c, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, y * y * C + c, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, z * z * C + c],
        ],
        dtype=np.float64,
    )


def robust_world_up(c2w: np.ndarray) -> np.ndarray:
    ups = -np.asarray(c2w, dtype=np.float64)[:, :3, 1]
    return normalize(np.median(ups, axis=0))


def look_at_c2w(center: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    center = np.asarray(center, dtype=np.float64)
    forward = normalize(np.asarray(target, dtype=np.float64) - center)
    up = normalize(up)
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-7:
        raise ValueError("Look-at forward is parallel to world up")
    right = normalize(right)
    down = normalize(np.cross(forward, right))
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = np.stack([right, down, forward], axis=1)
    result[:3, 3] = center
    return result


def camera_roll_radians(c2w: np.ndarray, world_up: np.ndarray) -> float:
    """Measure image-plane roll relative to the no-roll world-up frame."""
    pose = np.asarray(c2w, dtype=np.float64)
    reference = look_at_c2w(pose[:3, 3], pose[:3, 3] + pose[:3, 2], world_up)
    right = pose[:3, 0]
    return float(
        math.atan2(
            float(right @ reference[:3, 1]),
            float(right @ reference[:3, 0]),
        )
    )


def look_at_preserve_roll_c2w(
    center: np.ndarray,
    target: np.ndarray,
    world_up: np.ndarray,
    roll_radians: float,
) -> np.ndarray:
    pose = look_at_c2w(center, target, world_up)
    right0 = pose[:3, 0].copy()
    down0 = pose[:3, 1].copy()
    cosine = math.cos(roll_radians)
    sine = math.sin(roll_radians)
    pose[:3, 0] = cosine * right0 + sine * down0
    pose[:3, 1] = -sine * right0 + cosine * down0
    return pose


def median_camera_baseline(c2w: np.ndarray) -> float:
    centers = c2w[:, :3, 3]
    distances = []
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            distance = float(np.linalg.norm(centers[i] - centers[j]))
            if np.isfinite(distance) and distance > 1e-7:
                distances.append(distance)
    return float(np.median(distances)) if distances else 1.0

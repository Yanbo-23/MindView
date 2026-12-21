import numpy as np
import pytest

from mindcue.__main__ import cases
from mindcue.camera import predict_camera
from mindcue.instructions import SUPPORTED_TASKS, parse_instruction
from mindcue.selection import _reliable_coverage, select_views


def test_benchmark_instructions_and_core_order():
    tasks = set()
    pairs = list(cases())
    assert len(pairs) == 1500
    for row, core in pairs:
        spec = parse_instruction(row["task_type"], row["instruction"])
        assert spec.actions or spec.queries
        assert len(core) == 6 and core == sorted(set(core))
        tasks.add(spec.task)
    assert tasks == SUPPORTED_TASKS


def scene(scale):
    return {
        "extrinsics_w2c": np.tile(np.eye(3, 4), (10, 1, 1)),
        "intrinsics": np.tile(np.eye(3), (10, 1, 1)),
        "scale": scale,
    }


@pytest.mark.parametrize("scale", [1.5, 3.0])
def test_motion_uses_the_current_heading_and_metric_scale(scale):
    spec = parse_instruction(
        "composition", "Turn right about 90 degrees, then move forward about 0.6 meters."
    )
    target = predict_camera(spec, scene(scale), [])
    np.testing.assert_allclose(target.c2w[:3, 3] * scale, [0.6, 0, 0], atol=1e-8)


@pytest.mark.parametrize("scale", [1.5, 3.0])
def test_object_distance_uses_the_same_scale(scale):
    spec = parse_instruction(
        "obj_loc",
        "Target object:\nThe chair.\n\nPosition the camera approximately 3 meters from the target.",
    )
    center = np.array([0.0, 0.0, 4.0])
    chair = {
        "query": "chair",
        "is_core": True,
        "view_index": 0,
        "centroid_world": center,
        "sample_points_world": [center],
        "area_fraction": 0.1,
        "center_distance": 0.0,
        "score": 1.0,
    }
    target = predict_camera(spec, scene(scale), [chair])
    assert np.linalg.norm(target.c2w[:3, 3] - center) * scale == pytest.approx(3.0)


def test_coverage_limits_evidence_from_one_view():
    coverage = [set(range(20)), set(range(15)) | set(range(20, 100))]
    assert _reliable_coverage(coverage, 0, 100) == pytest.approx(0.20)
    assert _reliable_coverage([set(range(100)), set()], 0, 100) == pytest.approx(0.05)


def test_empty_surface_preserves_only_the_ordered_core():
    geo = scene(1.0)
    geo.update(depth=np.zeros((10, 8, 8)), depth_conf=np.ones((10, 8, 8)))
    spec = parse_instruction("rotation", "Turn around.")
    target = predict_camera(spec, geo, [])
    core = [0, 2, 3, 5, 8, 9]
    assert select_views(geo, target, core, anchored=True) == core

import pytest
import torch

from mindcue.scale import estimate_scale


class MetricModel:
    """Predict points on the optical axis, with red intensity encoding depth."""

    def infer(self, rgb, *, resolution_level, use_fp16):
        depth = 10 * rgb[:, 0]
        zero = torch.zeros_like(depth)
        return {"points": torch.stack((zero, zero, depth), -1), "mask": rgb[:, 1] > 0}


@pytest.mark.parametrize("batch_size", [1, 2, 3])
def test_fit_over_pixels_and_ignore_invalid_views(batch_size):
    rgb = torch.ones(4, 3, 1, 1)
    rgb[:, 0, 0, 0] = torch.tensor([0.2, 0.6, 0.7, 0.8])
    rgb[2, 1] = 0
    depth = torch.tensor([1.0, 2.0, 1.0, float("nan")]).reshape(4, 1, 1, 1)
    intrinsics = torch.eye(3).repeat(4, 1, 1)
    scale = estimate_scale(MetricModel(), rgb, depth, intrinsics, batch_size=batch_size)
    assert scale == pytest.approx((1 * 2 + 2 * 6) / (1 + 4))


def test_pixel_intrinsics_and_off_axis_points():
    rgb = torch.ones(1, 3, 1, 2)
    intrinsics = torch.tensor([[[2.0, 0, 1], [0, 2.0, 0], [0, 0, 1.0]]])
    depth = torch.ones(1, 1, 2)
    # At x=0 the VGGT ray is (-0.5, 0, 1). The predicted points are (0, 0, 10).
    assert estimate_scale(MetricModel(), rgb, depth, intrinsics) == pytest.approx(20 / (2 + 0.5**2))


@pytest.mark.parametrize("failure", ["no_valid_pixels", "singular", "mismatch", "invalid_rgb"])
def test_invalid_calibration_raises(failure):
    rgb = torch.ones(1, 3, 1, 1)
    depth = torch.ones(1, 1, 1)
    intrinsics = torch.eye(3).unsqueeze(0)
    if failure == "no_valid_pixels":
        rgb[:, 1] = 0
    elif failure == "singular":
        intrinsics[0, 2] = 0
    elif failure == "invalid_rgb":
        rgb[0, 0] = float("nan")
    else:
        depth = torch.ones(1, 2, 1)
    with pytest.raises(ValueError):
        estimate_scale(MetricModel(), rgb, depth, intrinsics)

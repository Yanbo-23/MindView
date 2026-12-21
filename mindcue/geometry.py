"""Predict geometry and metric scale from the same ordered input images."""

from pathlib import Path

import numpy as np
import torch
from moge.model.v2 import MoGeModel
from PIL import Image
from vggt.models.vggt import VGGT
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

from .scale import estimate_scale


def load_image(path):
    with Image.open(path) as image:
        width, height = image.size
        side = min(width, height)
        x, y = (width - side) // 2, (height - side) // 2
        square = image.convert("RGB").crop((x, y, x + side, y + side))
        return square.resize((512, 512), Image.Resampling.LANCZOS)


class Geometry:
    def __init__(self, models: Path):
        self.vggt = VGGT.from_pretrained(str(models / "VGGT-1B")).cuda().eval()
        self.moge = MoGeModel.from_pretrained(models / "moge-2-vits-normal/model.pt").cuda().eval()

    @torch.inference_mode()
    def __call__(self, images):
        pixels = np.stack(
            [np.asarray(im.resize((518, 518), Image.Resampling.BICUBIC)) for im in images]
        )
        rgb = torch.from_numpy(pixels).permute(0, 3, 1, 2).contiguous().float().div_(255).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = self.vggt(rgb[None])
            poses, intrinsics = pose_encoding_to_extri_intri(prediction["pose_enc"], rgb.shape[-2:])

        depth = prediction["depth"][0].half()
        scale = estimate_scale(self.moge, rgb, depth, intrinsics[0].float(), batch_size=5)
        return {
            "extrinsics_w2c": poses[0].float().cpu().numpy(),
            "intrinsics": intrinsics[0].float().cpu().numpy(),
            "depth": depth.float().cpu().numpy(),
            "depth_conf": prediction["depth_conf"][0].half().float().cpu().numpy(),
            "scale": scale,
        }

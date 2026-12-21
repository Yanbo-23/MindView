"""Locate the objects named in a query and lift their masks into the scene."""

from pathlib import Path

import numpy as np
import torch
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model
from torch.nn import functional as F

from .poses import invert_se3


def sam_prompt_variants(query: str) -> list[str]:
    """Use alternate labels for compound nouns."""
    normalized = " ".join(query.lower().replace("_", " ").split())
    table = {
        "file cabinet": ["file cabinet", "filing cabinet", "cabinet"],
        "range hood": ["range hood", "kitchen hood", "hood"],
        "tv monitor": ["tv monitor", "television", "monitor"],
        "dish drying rack": ["dish drying rack", "dish rack"],
        "toilet paper": ["toilet paper", "toilet paper roll"],
        "toilet paper dispenser": ["toilet paper dispenser", "paper dispenser"],
    }
    return list(dict.fromkeys(table.get(normalized, [normalized])))


def _box_iou(left: np.ndarray, right: np.ndarray) -> float:
    x0 = max(float(left[0]), float(right[0]))
    y0 = max(float(left[1]), float(right[1]))
    x1 = min(float(left[2]), float(right[2]))
    y1 = min(float(left[3]), float(right[3]))
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area_left = max(0.0, float(left[2] - left[0])) * max(0.0, float(left[3] - left[1]))
    area_right = max(0.0, float(right[2] - right[0])) * max(0.0, float(right[3] - right[1]))
    union = area_left + area_right - intersection
    return intersection / union if union > 0 else 0.0


def lift_instance(
    probability_512: torch.Tensor,
    *,
    score: float,
    box_512: np.ndarray,
    query: str,
    view_index: int,
    instance_index: int,
    is_core: bool,
    depth: np.ndarray,
    depth_conf: np.ndarray,
    extrinsic_w2c: np.ndarray,
    intrinsic: np.ndarray,
    max_points: int = 2048,
) -> dict | None:
    """Lift one already-sigmoided SAM3 probability mask into VGGT world space."""
    if probability_512.ndim == 3:
        probability_512 = probability_512.squeeze(0)
    if probability_512.ndim != 2:
        raise ValueError(f"Unexpected SAM3 mask shape: {tuple(probability_512.shape)}")
    height, width = depth.shape
    resized = F.interpolate(
        probability_512[None, None].float(),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    binary = resized > 0.5
    # Two-pixel erosion at VGGT resolution suppresses boundary depth mixing.
    eroded = (
        F.avg_pool2d(binary[None, None].float(), kernel_size=5, stride=1, padding=2)[0, 0] > 0.999
    )
    if int(eroded.sum()) >= 24:
        binary = eroded
    mask = binary.cpu().numpy()
    confidence = np.asarray(depth_conf, dtype=np.float64)
    finite_conf = confidence[np.isfinite(confidence)]
    conf_threshold = float(np.median(finite_conf)) if len(finite_conf) else np.inf
    valid = (
        mask
        & np.isfinite(depth)
        & (depth > 1e-6)
        & np.isfinite(confidence)
        & (confidence >= conf_threshold)
    )
    if np.count_nonzero(valid) < 24:
        valid = mask & np.isfinite(depth) & (depth > 1e-6) & np.isfinite(confidence)
    yy, xx = np.nonzero(valid)
    if len(xx) < 12:
        return None
    z = np.asarray(depth[yy, xx], dtype=np.float64)
    low, high = np.percentile(z, [5.0, 95.0])
    inlier = (z >= low) & (z <= high)
    xx, yy, z = xx[inlier], yy[inlier], z[inlier]
    if len(xx) < 12:
        return None
    if len(xx) > max_points:
        choose = np.linspace(0, len(xx) - 1, max_points).round().astype(int)
        xx, yy, z = xx[choose], yy[choose], z[choose]
    cam = np.stack(
        [
            (xx - intrinsic[0, 2]) * z / intrinsic[0, 0],
            (yy - intrinsic[1, 2]) * z / intrinsic[1, 1],
            z,
        ],
        axis=1,
    )
    c2w = invert_se3(extrinsic_w2c)
    world = cam @ c2w[:3, :3].T + c2w[:3, 3]
    center = np.median(world, axis=0)
    keep_points = world
    if len(keep_points) > 128:
        choose = np.linspace(0, len(keep_points) - 1, 128).round().astype(int)
        keep_points = keep_points[choose]
    probability_np = probability_512.detach().float().cpu().numpy()
    x0, y0, x1, y1 = [float(value) for value in box_512]
    box_center_x = 0.5 * (x0 + x1) / 512.0
    box_center_y = 0.5 * (y0 + y1) / 512.0
    center_distance = float(np.hypot(box_center_x - 0.5, box_center_y - 0.5) / np.hypot(0.5, 0.5))
    return {
        "query": query,
        "view_index": int(view_index),
        "instance_index": int(instance_index),
        "is_core": bool(is_core),
        "score": float(score),
        "area_fraction": float(np.mean(probability_np > 0.5)),
        "center_distance": center_distance,
        "centroid_world": center.astype(float).tolist(),
        "sample_points_world": keep_points.astype(float).tolist(),
    }


def _detections(processor, state, query):
    candidates = []
    for prompt in sam_prompt_variants(query):
        processor.reset_all_prompts(state)
        result = processor.set_text_prompt(prompt=prompt, state=state)
        scores = result["scores"].float().cpu().tolist()
        boxes = result["boxes"].float().cpu().numpy()
        candidates.extend(zip(scores, boxes, result["masks_logits"]))

    if not candidates:
        return
    candidates.sort(key=lambda item: -item[0])
    best = candidates[0][0]
    threshold = 0.25 if best >= 0.25 else max(0.05, 0.45 * best)
    kept = []
    for score, box, mask in candidates:
        if score < threshold or len(kept) == 8:
            break
        if any(_box_iou(box, other) >= 0.85 for other in kept):
            continue
        kept.append(box)
        yield score, box, mask


class Objects:
    def __init__(self, checkpoint: Path):
        model = build_sam3_image_model(
            checkpoint_path=str(checkpoint), load_from_HF=False, device="cuda"
        )
        self.processor = Sam3Processor(model, device="cuda", confidence_threshold=0.05)

    @torch.inference_mode()
    def __call__(self, images, queries, core, geometry):
        observations = []
        for view, image in enumerate(images):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                state = self.processor.set_image(image)
            for query in dict.fromkeys(q.text for q in queries):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    instances = list(_detections(self.processor, state, query))
                for rank, (score, box, mask) in enumerate(instances):
                    observation = lift_instance(
                        mask.float(),
                        score=score,
                        box_512=box,
                        query=query,
                        view_index=view,
                        instance_index=rank,
                        is_core=view in core,
                        depth=geometry["depth"][view].reshape(geometry["depth"].shape[1:3]),
                        depth_conf=geometry["depth_conf"][view].reshape(
                            geometry["depth"].shape[1:3]
                        ),
                        extrinsic_w2c=geometry["extrinsics_w2c"][view],
                        intrinsic=geometry["intrinsics"][view],
                    )
                    if observation is not None:
                        observations.append(observation)
        return observations

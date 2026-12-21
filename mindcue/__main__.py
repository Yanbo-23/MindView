"""Select views from MindView-Bench for generation and evaluation."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from tqdm import tqdm

from evaluation.benchmark_runner.benchmark.data_paths import image_path

from .camera import predict_camera
from .instructions import parse_instruction
from .selection import select_views

INDEX = Path(__file__).resolve().parents[1] / "evaluation/data/merged_dataset_final.jsonl"


def cases(index=INDEX):
    """Pair consecutive core and pool records without exposing targets to the selector."""
    with index.open() as stream:
        rows = iter(map(json.loads, stream))
        for small, core, pool in zip(rows, rows, rows, strict=True):
            if [small["shot"], core["shot"], pool["shot"]] != [3, 6, 10]:
                raise ValueError("Expected groups of 3, 6 and 10 views")
            frames = pool["contexts_frame_id"]
            required = core["contexts_frame_id"]
            indices = [i for i, frame in enumerate(frames) if frame in required]
            fields = ("dataset", "scene_id", "task_type", "anchor_frame_id", "instruction")
            if (
                any(core[key] != pool[key] for key in fields)
                or len(frames) != 10
                or len(set(frames)) != 10
                or len(indices) != 6
                or [frames[i] for i in indices] != required
            ):
                raise ValueError(f"Inconsistent input views for {pool['sample_id']}")
            yield pool, indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("resources/data"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--output", type=Path, default=Path("outputs/mindcue/contexts.jsonl"))
    parser.add_argument("--limit", type=int, help="Run only the first N examples")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.output.exists():
        parser.error(f"{args.output} already exists. Choose a new --output path.")

    from .geometry import Geometry, load_image
    from .objects import Objects

    roots = SimpleNamespace(
        scannet_root=args.data_root / "scannet",
        scannetpp_root=args.data_root / "scannetpp",
        arkitscenes_root=args.data_root / "arkitscenes",
        data_split="val",
    )
    examples = list(cases())[: args.limit]
    reconstruct = Geometry(args.models)
    segment = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for row, core in tqdm(examples, desc="Selecting views"):
        spec = parse_instruction(row["task_type"], row["instruction"])
        frames = row["contexts_frame_id"]
        images = [
            load_image(image_path(roots, row["dataset"], row["scene_id"], frame))
            for frame in frames
        ]
        geometry = reconstruct(images)
        observations = []
        if spec.queries:
            if segment is None:
                segment = Objects(args.models / "sam3/sam3.pt")
            observations = segment(images, spec.queries, core, geometry)
        target = predict_camera(spec, geometry, observations)
        chosen = select_views(geometry, target, core, anchored=bool(row["anchor_frame_id"]))
        output = dict(row, contexts_frame_id=[frames[i] for i in chosen])
        results.append(output)
    with args.output.open("x", encoding="utf-8") as stream:
        for result in results:
            stream.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()

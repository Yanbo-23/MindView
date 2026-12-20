"""Check the benchmark index, report settings and Python syntax."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    data = root / "data/merged_dataset_final.jsonl"
    manifest = json.loads((root / "data/manifest.json").read_text())
    payload = data.read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest["sha256"]:
        raise SystemExit("[Error] Benchmark checksum differs from evaluation/data/manifest.json")
    records = [json.loads(line) for line in payload.splitlines()]
    if len(records) != manifest["num_rows"]:
        raise SystemExit("[Error] Benchmark row count differs from evaluation/data/manifest.json")
    spec = importlib.util.spec_from_file_location("evaluation_report", root / "benchmarker_metrics/build_metric_report.py")
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    config = json.loads((root / "benchmarker_metrics/metric_report_config.json").read_text())
    report.validate_config(config)
    report.validate_dataset(data, config["benchmark"])
    selected = Path(os.environ.get("INPUT_JSON", report.DEFAULT_DATASET)).resolve()
    protocol = os.environ.get("REPORT_PROTOCOL", "selected")
    if protocol == "paper":
        if report.sha256_file(selected) != manifest["sha256"]:
            raise SystemExit("[Error] Context scaling requires the complete benchmark index.")
        label = f"{len(records):,} context scaling records"
    elif selected == report.DEFAULT_DATASET.resolve() and not selected.exists():
        # A fresh clone includes the index. The images and test split come from Hugging Face.
        label = f'{manifest["num_groups"]:,} standard cases in the index'
        print("[check] Download MindView-Bench before running evaluation.")
    else:
        effective = report.selected_protocol_config(config, selected)
        report.validate_dataset(selected, effective["benchmark"])
        kind = "standard" if selected == report.DEFAULT_DATASET.resolve() else "selected"
        label = f'{effective["benchmark"]["expected_num_samples"]:,} {kind} cases'
    for path in root.rglob("*.py"):
        if "__pycache__" not in path.parts:
            ast.parse(path.read_text(), filename=str(path))
    print(f"[check] Verified {label}, benchmark checksum and Python syntax.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        raise SystemExit(f"[Error] {exc}") from exc

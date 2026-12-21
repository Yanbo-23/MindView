"""The public commands must select the same cases for generation and scoring."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.fixture
def project(tmp_path):
    """Use the published index without downloading images or touching local outputs."""
    source = Path(__file__).resolve().parents[1]
    evaluation = tmp_path / "evaluation"
    for folder in (Path("."), Path("benchmark_runner"), Path("benchmarker_metrics")):
        (evaluation / folder).mkdir(parents=True)
        for script in (source / folder).glob("*.sh"):
            shutil.copy(script, evaluation / folder)
    for name in ("check.py", "benchmarker_metrics/build_metric_report.py",
                 "benchmarker_metrics/metric_report_config.json"):
        shutil.copy(source / name, evaluation / name)
    shutil.copytree(source / "data", evaluation / "data")

    index = evaluation / "data/merged_dataset_final.jsonl"
    standard = tmp_path / "resources/MindView-Bench/data/test.jsonl"
    standard.parent.mkdir(parents=True)
    with index.open("rb") as rows:
        standard.write_bytes(b"".join(line for line in rows if json.loads(line)["shot"] == 6))
    return standard, index


def run(root, *args, **env):
    return subprocess.run(
        ["bash", "evaluation/run.sh", *args], cwd=root,
        env={"PATH": os.environ["PATH"], "PYTHON_BIN": sys.executable, **env},
        capture_output=True, text=True,
    )


def test_standard_split_is_complete_and_can_be_checked_before_download(tmp_path, project):
    standard, _ = project
    check = run(tmp_path, "check")
    assert check.returncode == 0 and "1,500 standard cases" in check.stdout
    standard.write_bytes(standard.read_bytes().splitlines(True)[0])
    incomplete = run(tmp_path, "check")
    assert incomplete.returncode != 0 and "1,500 standard cases" in incomplete.stderr
    standard.unlink()
    offline = run(tmp_path, "check")
    assert offline.returncode == 0 and "1,500 standard cases in the index" in offline.stdout


def test_explicit_modes_override_old_config_and_keep_separate_outputs(tmp_path, project):
    standard, index = project
    config = tmp_path / "config.env"
    config.write_text(f'INPUT_JSON="{standard}"\nREPORT_PROTOCOL=selected\nSHOTS=6\n')
    subset = tmp_path / "small set.jsonl"
    subset.write_bytes(standard.read_bytes().splitlines(True)[0])
    cases = [
        ([], standard, "6", "selected", "evaluation"),
        (["--context-scaling"], index, "3,6,10", "paper", "context_scaling"),
        (["--subset", subset.name], subset, "6", "selected", "subset"),
    ]
    # Capture the report command and its inherited settings without scoring images.
    capture = tmp_path / "capture"
    capture.write_text(f"#!{sys.executable}\n" + """
import json, os, sys
print(json.dumps([sys.argv[1:], os.environ["SHOTS"], os.environ.get("VGGT_CANONICAL_JSON")]))
""")
    capture.chmod(0o755)
    for flags, source, shots, protocol, folder in cases:
        result = run(tmp_path, *flags, "report", "bagel", CONFIG_FILE=str(config), PYTHON_BIN=str(capture))
        assert result.returncode == 0, result.stderr
        argv, actual_shots, reference = json.loads(result.stdout)
        output = tmp_path / "outputs" / folder
        assert argv[argv.index("--dataset-jsonl") + 1] == str(source)
        assert argv[argv.index("--protocol") + 1] == protocol
        assert argv[argv.index("--metrics-root") + 1] == str(output / "metrics")
        assert argv[argv.index("--reports-root") + 1] == str(output / "reports")
        assert "--output-dir" not in argv
        assert actual_shots == shots
        if protocol == "selected":
            assert reference == str(index)


def test_standard_generation_and_custom_reference(tmp_path, project):
    standard, _ = project
    result = run(tmp_path, "generate", "bagel", BAGEL_PYTHON="/bin/echo")
    assert result.returncode == 0, result.stderr
    assert f"--input_json {standard} " in result.stdout
    assert f"--output_root {tmp_path}/outputs/evaluation/generations " in result.stdout

    source = tmp_path / "reference.json"
    env = {"PATH": os.environ["PATH"], "VGGT_COMMON_REFERENCE_GENERATION_RESULTS": str(source)}
    resolved = subprocess.check_output(
        ["bash", "-c", 'source evaluation/env.sh && echo "$SHOTS|${VGGT_CANONICAL_JSON:-}|$VGGT_COMMON_REFERENCE_GENERATION_RESULTS"'],
        cwd=tmp_path, env=env, text=True,
    )
    assert resolved.strip() == f"6||{source}"

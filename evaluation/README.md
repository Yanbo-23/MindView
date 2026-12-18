# Evaluate MindView

Run commands from the repository root. First [download the images](../README.md#download-resources)
and [set up the environments](../README.md#configure-and-run).
If you already have predictions, you only need the benchmark and
[metric environment](benchmarker_metrics/README.md#installation).

```bash
cp -n config.env.example config.env
export CONFIG_FILE="$PWD/config.env"
```

Edit `config.env` if you use different paths. The launchers read it when
`CONFIG_FILE` is set. Assignments in the file override shell variables.
For these examples, leave `INPUT_JSON`, `REPORT_PROTOCOL`, `VGGT_CANONICAL_JSON`
and the output directory overrides commented in the config. In particular,
a fixed `INPUT_JSON` would override the ten-case selection below.
Run `bash evaluation/run.sh check` after setting the paths.

## Inputs and protocols

Each case has a target photo, an instruction and three nested sets of RGB
views. C3 uses three views, C6 adds three, and C10 adds another four. Keep
the target out of the model inputs. Preserve the instruction and view order.

| Run | Input | `REPORT_PROTOCOL` |
| --- | --- | --- |
| Standard C6 | [1,500 cases](../README.md#run-c6) from `resources/MindView-Bench/data/test.jsonl` | `selected` |
| Context study | All 4,500 records in `evaluation/data/merged_dataset_final.jsonl` | `paper` (default) |
| Small test | C6 rows from `sample_subset.py` | `selected` |

VGGT always scores against the same ten views. For C6 and subsets, set
`VGGT_CANONICAL_JSON` to the 4,500-record index so VGGT can find them.
Give each run its own `OUTPUTS_ROOT` to keep predictions and scores together.

### Reproducible ten-example smoke test

```bash
python evaluation/sample_subset.py --count 10 --seed 42 \
  --output-jsonl outputs/sample10/input.jsonl

INPUT_JSON="$PWD/outputs/sample10/input.jsonl" \
VGGT_CANONICAL_JSON="$PWD/evaluation/data/merged_dataset_final.jsonl" \
REPORT_PROTOCOL=selected OUTPUTS_ROOT="$PWD/outputs/sample10" \
bash evaluation/run.sh all bagel-sft-final
```

The sampler ranks IDs by a hash of the seed and ID, then writes the selected
rows in their original order. Check `outputs/sample10/input.manifest.json` for
IDs and task counts. Seed 42 covers six of the seven tasks. Use the scores to
check the pipeline and run all 1,500 cases for a benchmark result.

To check paths on CPU without model weights, run the sampler above, then
use `dummy`. It labels the first input image with the sample ID and
saves a copy in a separate directory.

```bash
INPUT_JSON="$PWD/outputs/sample10/input.jsonl" \
OUTPUTS_ROOT="$PWD/outputs/cpu-check" API_NUM_WORKERS=1 \
bash evaluation/run.sh generate dummy
```

### Run existing models

For the full C3/C6/C10 study, run both BAGEL variants in one command.

```bash
OUTPUTS_ROOT="$PWD/outputs/context" bash evaluation/run.sh all bagel bagel-sft-final
```

To run stages separately, keep the same input, protocol and output paths
for each stage. Specify the model IDs to avoid launching all twelve models.

```bash
(
  set -e
  export OUTPUTS_ROOT="$PWD/outputs/context"
  bash evaluation/run.sh generate bagel bagel-sft-final
  bash evaluation/run.sh metrics bagel bagel-sft-final
  bash evaluation/run.sh report bagel bagel-sft-final
)
```

See [model settings](benchmark_runner/README.md) and [metric settings](benchmarker_metrics/README.md)
for GPU selection, checkpoints and resume options.

## Evaluate images generated outside this repository

For C6, put one **512 × 512 RGB PNG** for each of the 1,500 sample IDs
in `predictions/`. Use `<sample_id>.png` for each filename and keep unrelated
images in a separate directory.
Replace `my-model` with a directory name for your method.

```bash
(
  set -e
  export CONFIG_FILE="$PWD/config.env"
  export INPUT_JSON="$PWD/resources/MindView-Bench/data/test.jsonl"
  export VGGT_CANONICAL_JSON="$PWD/evaluation/data/merged_dataset_final.jsonl"
  export REPORT_PROTOCOL=selected OUTPUTS_ROOT="$PWD/outputs/external_c6"
  source evaluation/env.sh

  "$PYTHON_BIN" evaluation/import_predictions.py \
    --predictions-dir "$PWD/predictions" --model my-model
  bash evaluation/run.sh metrics my-model
  bash evaluation/run.sh report my-model
)
```

The subshell loads the same paths for the importer and the scoring scripts.
For a smaller set, change `INPUT_JSON` to the subset file and use a fresh
`OUTPUTS_ROOT`. To check the files first, run just the import step with
`--dry-run`. Each import needs a new destination. After a successful import
you can rerun the last two commands with the same settings.

The importer checks every input row against the benchmark, copies predictions
unchanged and center-crops the target as the generator does. It writes
`generations/my-model/external/generation_results.json` under `OUTPUTS_ROOT`.

<details>
<summary>Input records and image paths</summary>

Each JSONL row contains `sample_id`, `dataset`, `task_type`, `scene_id`,
`gt_frame_id`, `anchor_frame_id`, `shot`, `contexts_frame_id` and `instruction`.

| Dataset root | RGB path below the root |
| --- | --- |
| `SCANNET_ROOT` | `<scene>/color/<frame>.jpg` |
| `SCANNETPP_ROOT` | `color/<split>/<scene>/<frame>.jpg` |
| `ARKITSCENES_ROOT` | `color/<split>/<scene>/<scene>_<frame>.png` |

The default split is `val`. Depth files use `depth` in place of `color`
and the `.png` extension. Values are in millimeters.

The importer adds these fields to each record in `generation_results.json`.

| Field | Value |
| --- | --- |
| `model`, `status` | Method ID and `success` |
| `prediction.image_path`, `pred_image` | Saved RGB prediction |
| `ground_truth.image_path`, `gt_image` | Preprocessed target JPEG |
| `ground_truth.source_path` | Original RGB path used to find the depth map |
| `contexts.source_paths`, `input.image_paths` | Individual RGB paths in input order |

</details>

## Scores and validation

Read `reports/scores_by_model.csv` under the chosen `OUTPUTS_ROOT`.
The [scoring guide](benchmarker_metrics/README.md#how-scores-are-computed)
explains the six scores and how the report weights tasks and view counts.

`bash evaluation/run.sh check` verifies the index checksum and script syntax.
It also validates an existing metrics directory. Use the CPU example above
to check image paths. For the test suite, run in the metrics environment.

```bash
.venv/metrics/bin/python -m pip install -r evaluation/requirements-dev.txt
PYTHONPATH=evaluation/benchmark_runner:evaluation/benchmarker_metrics \
  .venv/metrics/bin/python -m pytest evaluation/tests evaluation/benchmarker_metrics/tests
```

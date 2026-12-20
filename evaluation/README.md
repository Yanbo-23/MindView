# Evaluate MindView

Run commands from the repository root. First [download the images](../README.md#download-resources)
and [set up the environments](../README.md#configure-and-run).
If you already have predictions, you only need the benchmark and
[metric environment](benchmarker_metrics/README.md#installation).

```bash
cp -n config.env.example config.env
export CONFIG_FILE="$PWD/config.env"
```

Edit `config.env` if you use different paths. Keep the same config and
output directory for generation, scoring and reporting.

## Run existing models

The standard benchmark uses the 1,500 cases in
`resources/MindView-Bench/data/test.jsonl`. Each model receives six ordered
photos and an instruction. Keep the target photo out of the inputs.

```bash
bash evaluation/run.sh check
bash evaluation/run.sh all bagel-sft-final
```

The launcher writes predictions, metrics and reports to
`outputs/evaluation/`. To compare BAGEL and BAGEL-SFT, run the stages
separately with both model IDs. Set `OUTPUTS_ROOT` to keep this comparison
separate from the single-model run.

```bash
(
  set -e
  export OUTPUTS_ROOT="$PWD/outputs/comparison"
  bash evaluation/run.sh generate bagel bagel-sft-final
  bash evaluation/run.sh metrics bagel bagel-sft-final
  bash evaluation/run.sh report bagel bagel-sft-final
)
```

Specify the model IDs to avoid launching all twelve models, including API
models. See [model settings](benchmark_runner/README.md) and
[metric settings](benchmarker_metrics/README.md) for checkpoints, GPU selection
and resume options. To vary the number of input views, see
[Context Scaling](context_scaling/README.md).

## Quick example

Select ten cases and run the same three stages on that subset.

```bash
python evaluation/sample_subset.py --count 10 --seed 42 \
  --output-jsonl outputs/sample10/input.jsonl
OUTPUTS_ROOT="$PWD/outputs/sample10" \
  bash evaluation/run.sh --subset outputs/sample10/input.jsonl all bagel-sft-final
```

The sampler preserves input order and records the IDs and task counts in
`outputs/sample10/input.manifest.json`. Seed 42 covers six of the seven tasks.
Use the result to check your setup. For benchmark comparisons, score all
1,500 cases.

To check image paths on CPU, run the sampler above and use `dummy`. It labels
a copy of the first input photo with the sample ID.

```bash
OUTPUTS_ROOT="$PWD/outputs/cpu-check" API_NUM_WORKERS=1 \
  bash evaluation/run.sh --subset outputs/sample10/input.jsonl generate dummy
```

The `--subset` option takes precedence over input settings in `config.env`.
Its default output directory is `outputs/subset/`. For multiple subsets, pick
a separate `OUTPUTS_ROOT` for each one.

## Evaluate images generated outside this repository

Put one **512 × 512 RGB PNG** for each of the 1,500 sample IDs
in `predictions/`. Use `<sample_id>.png` for each filename and keep unrelated
images in a separate directory.
Replace `my-model` with a directory name for your method.

```bash
(
  set -e
  export CONFIG_FILE="$PWD/config.env"
  export OUTPUTS_ROOT="$PWD/outputs/external"
  source evaluation/env.sh

  "$PYTHON_BIN" evaluation/import_predictions.py \
    --predictions-dir "$PWD/predictions" --model my-model
  bash evaluation/run.sh metrics my-model
  bash evaluation/run.sh report my-model
)
```

The subshell loads the same paths for the importer and the scoring scripts.
For a smaller set, pass `--input-jsonl FILE` to the importer and
`--subset FILE` before `metrics` and `report`. Use a fresh `OUTPUTS_ROOT`
and keep it the same across all three steps.

To check the files first, run the import step with `--dry-run`. Each import
needs a new destination. After a successful import you can rerun the last
two commands with the same settings.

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
explains the six scores and how the report weights tasks.

`bash evaluation/run.sh check` verifies the index checksum and script syntax.
It also checks the test split after download and validates any metrics in the
selected output directory. Use the CPU example above
to check image paths. For the test suite, run in the metrics environment.

```bash
.venv/metrics/bin/python -m pip install -r evaluation/requirements-dev.txt
PYTHONPATH=evaluation/benchmark_runner:evaluation/benchmarker_metrics \
  .venv/metrics/bin/python -m pytest evaluation/tests evaluation/benchmarker_metrics/tests
```

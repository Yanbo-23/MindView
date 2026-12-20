# Evaluate MindView

## Download MindView-Bench

Run all commands from the repository root on Linux with Bash and Python 3.10.

If `hf` is missing, install the Hugging Face CLI separately from the model
environments.

```bash
python3.10 -m venv .venv/download
.venv/download/bin/python -m pip install huggingface_hub
export PATH="$PWD/.venv/download/bin:$PATH"
```

Download [MindView-Bench](https://huggingface.co/datasets/wangyanbo/MindView-Bench)
and extract the RGB images and depth maps.

```bash
hf download wangyanbo/MindView-Bench --repo-type dataset \
  --revision f89c6d8342cb0ed5ff098115967e23813ec250ce \
  --local-dir resources/MindView-Bench
python resources/MindView-Bench/scripts/prepare_data.py \
  --repo resources/MindView-Bench --output resources/data
```

The script verifies the archives and extracts 14,276 RGB images and 14,276
depth maps. To verify the files without extracting them, replace `--output resources/data`
with `--verify-only`.

## Configuration

For BAGEL-SFT, set up [generation](benchmark_runner/README.md#bagel-and-bagel-sft)
and [scoring](benchmarker_metrics/README.md#installation) in separate environments.
If you [already have predictions](#evaluate-images-generated-outside-this-repository),
you only need the benchmark and the scoring environment.

```bash
cp -n config.env.example config.env
export CONFIG_FILE="$PWD/config.env"
```

The [template](../config.env.example) uses the paths in the setup guides.
The copy command keeps any existing `config.env`. Edit it if your paths differ.
For a standard run, leave the optional input and output paths unset.
Repeat the `export` in each new shell and keep the same paths across stages.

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

You can check the benchmark index and preview ten examples before downloading
any images or weights.

```bash
bash evaluation/run.sh check
python evaluation/sample_subset.py --output-jsonl outputs/sample10/input.jsonl --dry-run
```

After [setup](#configuration), select the ten cases and run all three stages.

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

[Download MindView-Bench](#download-mindview-bench) and
[set up scoring](benchmarker_metrics/README.md#installation). You can skip BAGEL.

For each of the 1,500 sample IDs in `resources/MindView-Bench/data/test.jsonl`,
save one **512 × 512 RGB PNG** as `predictions/<sample_id>.png`.
Keep unrelated images in a separate directory. Replace `my-model` with a
directory name for your method and run from the repository root.

```bash
(
  set -e
  cp -n config.env.example config.env
  export CONFIG_FILE="$PWD/config.env"
  export OUTPUTS_ROOT="$PWD/outputs/external"
  source evaluation/env.sh

  "$PYTHON_BIN" evaluation/import_predictions.py \
    --predictions-dir "$PWD/predictions" --model my-model
  bash evaluation/run.sh metrics my-model
  bash evaluation/run.sh report my-model
)
```

Read the scores in `outputs/external/reports/scores_by_model.csv`.
The subshell keeps the output directory separate from standard runs.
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
Each task has equal weight. **Avg6** averages DINO-I, Semantic, Spatial,
Quality, [VGGT-RScore and VGGT-TScore](../vggt/README.md).
See the [scoring guide](benchmarker_metrics/README.md#how-scores-are-computed)
for metric definitions.

`bash evaluation/run.sh check` verifies the index checksum and script syntax.
It also checks the test split after download and validates any metrics in the
selected output directory. Use the CPU example above
to check image paths. For the test suite, run in the metrics environment.

```bash
.venv/metrics/bin/python -m pip install -r evaluation/requirements-dev.txt
PYTHONPATH=evaluation/benchmark_runner:evaluation/benchmarker_metrics \
  .venv/metrics/bin/python -m pytest evaluation/tests evaluation/benchmarker_metrics/tests
```

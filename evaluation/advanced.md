# Advanced evaluation

For the full benchmark, follow the [evaluation guide](README.md).
Run the examples below from the repository root with `mindview` active.

## Try ten samples

Preview the selected IDs and task counts before downloading images or model weights.

```bash
bash evaluation/run.sh check
python evaluation/sample_subset.py --output-jsonl outputs/sample10/input.jsonl --dry-run
```

After [preparation](README.md#1-preparation), save the subset.

```bash
python evaluation/sample_subset.py --count 10 --seed 42 \
  --output-jsonl outputs/sample10/input.jsonl
```

The sampler keeps the original row order and writes the IDs and task counts to
`outputs/sample10/input.manifest.json`. This seed covers six of the seven tasks.
Use all 1,500 samples for benchmark comparisons.

With [BAGEL-SFT](README.md#2-evaluate-bagel-sft) installed, run generation, scoring and reporting.

```bash
OUTPUTS_ROOT="$PWD/outputs/sample10" \
  bash evaluation/run.sh --subset outputs/sample10/input.jsonl all bagel-sft-final
```

To check image paths on CPU without loading a model, use `dummy`.
It labels a copy of the first input photo with the sample ID.

```bash
OUTPUTS_ROOT="$PWD/outputs/cpu-check" API_NUM_WORKERS=1 \
  bash evaluation/run.sh --subset outputs/sample10/input.jsonl generate dummy
```

## Import a subset of your own predictions

Use the [prediction format](README.md#3-evaluate-your-own-predictions).
For the ten samples above, put just those ten PNGs in `predictions/`.
Pass the same JSONL file to all three stages.

```bash
(
  set -e
  export OUTPUTS_ROOT="$PWD/outputs/external10"
  source evaluation/env.sh
  subset=outputs/sample10/input.jsonl
  "$PYTHON_BIN" evaluation/import_predictions.py --input-jsonl "$subset" \
    --predictions-dir predictions --model my-model
  bash evaluation/run.sh --subset "$subset" metrics my-model
  bash evaluation/run.sh --subset "$subset" report my-model
)
```

Add `--dry-run` to the import command alone to validate files without writing.
Each import needs a new destination. To resume scoring after a successful import,
rerun the block without the import command, keeping the same paths.

## Compare models

Specify model IDs explicitly. Omitting them from generation selects all twelve
models, including the four API models. This example compares BAGEL and BAGEL-SFT
in a separate output directory.

```bash
(
  set -e
  export OUTPUTS_ROOT="$PWD/outputs/comparison"
  bash evaluation/run.sh generate bagel bagel-sft-final
  bash evaluation/run.sh metrics bagel bagel-sft-final
  bash evaluation/run.sh report bagel bagel-sft-final
)
```

See [model settings](benchmark_runner/README.md) for other generators,
[scoring settings](benchmarker_metrics/README.md#reports-and-resume) for individual metrics and resume options,
and [Context Scaling](context_scaling/README.md) to vary the number of input views.

## Paths and configuration

- In each new shell, run `conda activate mindview` and `export CONFIG_FILE="$PWD/config.env"`.
- `cp -n` preserves an existing configuration. If it still points to older Python
  environments, update the interpreter paths using [config.env.example](../config.env.example).
- Leave optional input and output paths unset for the examples above.
  Assignments in `config.env` override exported variables.
- `--subset FILE` overrides the input path in `config.env`. Subsets default to
  `outputs/subset/`. Use a distinct `OUTPUTS_ROOT` for each subset and keep it
  the same across all stages. Read `reports/scores_by_model.csv` under that directory.

## Inputs and imported files

The standard test split has 1,500 cases. Give the generator the six ordered
photos and the instruction. Keep the target photo out of the inputs.

The [importer](import_predictions.py) checks each row against the benchmark,
copies the predictions unchanged and applies the same center crop to the target
as the generator. For `my-model`, it writes
`generations/my-model/external/generation_results.json` under `OUTPUTS_ROOT`.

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

## Validation and CPU tests

The dataset preparation script verifies the archives and extracts 14,276 RGB
images and 14,276 depth maps. To verify without extracting, replace
`--output resources/data` with `--verify-only` in the [preparation command](README.md#1-preparation).

`bash evaluation/run.sh check` verifies the index checksum and script syntax.
It also checks the test split after download and validates any metrics in the
selected output directory. To check image paths, use the [CPU example](#try-ten-samples).

Run the test suite in `mindview`.

```bash
python -m pip install -r evaluation/requirements-dev.txt
PYTHONPATH=evaluation/benchmark_runner:evaluation/benchmarker_metrics \
  python -m pytest evaluation/tests evaluation/benchmarker_metrics/tests
```

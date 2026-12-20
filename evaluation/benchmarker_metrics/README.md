# Score generated views

Run from the repository root. To score existing images, first
[import your predictions](../README.md#evaluate-images-generated-outside-this-repository).
Run both stages with the same configuration and output paths as
[generation](../README.md#run-existing-models). For a subset, repeat
`--subset FILE` before each stage.

```bash
export CONFIG_FILE="$PWD/config.env"
bash evaluation/run.sh metrics bagel-sft-final
bash evaluation/run.sh report bagel-sft-final
```

## Installation

The three scoring modules share a Python 3.10 environment. The Qwen judge uses
Transformers 4.57.6. Install VGGT in this environment after its dependencies.

```bash
python3.10 -m venv .venv/metrics
.venv/metrics/bin/python -m pip install \
  -r evaluation/requirements-judge.txt -r evaluation/requirements-vggt.txt \
  torch==2.5.1 torchvision==0.20.1 numpy==1.26.1 opencv-python==4.11.0.86 \
  accelerate einops safetensors
.venv/metrics/bin/python -m pip install --no-deps -e vggt
```

## Obtain metric checkpoints

Use the same checkpoints across all models. These paths match
[config.env.example](../../config.env.example).

```bash
hf download openai/clip-vit-large-patch14 \
  --revision 32bd64288804d66eefd0ccbe215aa642df71cc41 \
  --local-dir "$PWD/models/clip-vit-large-patch14"
hf download facebook/dinov2-large \
  --revision 47b73eefe95e8d44ec3623f8890bd894b6ea2d6c \
  --local-dir "$PWD/models/dinov2-large"
hf download Qwen/Qwen3-VL-30B-A3B-Instruct \
  --revision 9c4b90e1e4ba969fd3b5378b57d966d725f1b86c \
  --local-dir "$PWD/models/Qwen3-VL-30B-A3B-Instruct"
hf download facebook/VGGT-1B config.json model.safetensors \
  --revision 860abec7937da0a4c03c41d3c269c366e82abdf9 \
  --local-dir "$PWD/models/VGGT-1B"
```

If your checkpoints are elsewhere, update these paths in `config.env`.

| Model | Path variable |
| --- | --- |
| [CLIP](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41) | `CLIP_MODEL_NAME` |
| [DINOv2](https://huggingface.co/facebook/dinov2-large/tree/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c) | `DINO_MODEL_NAME` |
| [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct/tree/9c4b90e1e4ba969fd3b5378b57d966d725f1b86c) | `QWEN_MODEL_NAME` |
| [VGGT](https://huggingface.co/facebook/VGGT-1B/tree/860abec7937da0a4c03c41d3c269c366e82abdf9) | `VGGT_MODEL_PATH` |

[Return to setup](../../README.md#configure-and-run).

## How scores are computed

| Module | Input | Scores |
| --- | --- | --- |
| `clip_dino` | Target and prediction | DINO-I is feature cosine similarity × 100. CLIP-I is reported separately. |
| `qwen_vl` | Target and prediction for Semantic and Spatial, prediction alone for Quality | Qwen3-VL rates each dimension from 0 to 10. Multiply by 10 for the report. |
| `vggt` | Ten reference views, target and prediction | RScore measures rotation error. TScore measures translation error after scaling with sensor depth. |

The launcher looks up VGGT's ten reference images automatically. These
images are used for geometric scoring only. The generator still receives
the six input photos in the test split.

```text
RScore = 100 × clip(1 − rotation_error_deg / 60, 0, 1)
TScore = 100 × clip(1 − translation_error_m / 2, 0, 1)
```

Compute the scores per sample, average within each task, then average the
seven task means. Avg6 is the mean of the six primary scores. See
[Context Scaling](../context_scaling/README.md) for comparisons across view counts.

## Reports and resume

Read `outputs/evaluation/reports/scores_by_model.csv` for model comparisons.
[The report builder](build_metric_report.py) checks sample IDs, coverage and
metric settings across all three modules. CSV and JSON files retain full
precision. Files ending in `.paper.csv` round values for display.

- The launcher reads completed samples under `GENERATION_ROOT` and saves
  scores in `METRICS_ROOT/<method>/`. It snapshots the metadata so workers
  can finish writing new predictions during scoring.
- To inspect one metric, set the other modules to zero using `RUN_CLIP_DINO`,
  `RUN_QWEN_VL` and `RUN_VGGT`. Filter inputs with `SHOTS`, `TASKS`,
  `DATASETS`, `RUNS` or `MAX_SAMPLES`. A final report needs every selected
  sample and all six scores.
- Resume checks input bytes, metric code, settings and runtime. Set
  `OVERWRITE=1` and `SKIP_COMPLETED=0` in your config to recompute.
  `REPORT_OVERWRITE=1` replaces an existing report.

See [CPU tests](../README.md#scores-and-validation) for coverage, aggregation,
shared VGGT references and resume checks.

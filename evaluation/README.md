# Evaluate MindView

After [preparation](#1-preparation), choose [BAGEL-SFT](#2-evaluate-bagel-sft) or [your own predictions](#3-evaluate-your-own-predictions).

<a name="download-mindview-bench"></a>

## 1. Preparation

Set up the [evaluation environment](../docs/installation.md#evaluation).
From the repository root, download and extract [MindView-Bench](https://huggingface.co/datasets/wangyanbo/MindView-Bench).

```bash
conda activate mindview
hf download wangyanbo/MindView-Bench --repo-type dataset \
  --revision f89c6d8342cb0ed5ff098115967e23813ec250ce \
  --local-dir resources/MindView-Bench
python resources/MindView-Bench/scripts/prepare_data.py \
  --repo resources/MindView-Bench --output resources/data
```

Download the [metric checkpoints](benchmarker_metrics/README.md#obtain-metric-checkpoints).
Copy the configuration below. Edit `config.env` if your paths differ.

```bash
cp -n config.env.example config.env
export CONFIG_FILE="$PWD/config.env"
```

## 2. Evaluate BAGEL-SFT

Install the [BAGEL dependencies](../docs/installation.md#bagel) and
download [both checkpoints](benchmark_runner/README.md#bagel-and-bagel-sft).
Run all 1,500 cases below or [try ten samples](advanced.md#try-ten-samples).

```bash
bash evaluation/run.sh all bagel-sft-final
```

<a name="evaluate-images-generated-outside-this-repository"></a>

## 3. Evaluate Your Own Predictions

Complete [Preparation](#1-preparation). You can skip BAGEL.

Use the `sample_id` values from `resources/MindView-Bench/data/test.jsonl`.
Save one **512 × 512 RGB PNG** per ID in `predictions/`, with no extra images.

```text
predictions/
├── sample_00000001.png
├── sample_00000013.png
├── sample_00000019.png
└── ...
```

Replace `my-model` with a short name for your method, using no spaces.

```bash
(
  set -e
  export OUTPUTS_ROOT="$PWD/outputs/external"
  source evaluation/env.sh
  "$PYTHON_BIN" evaluation/import_predictions.py \
    --predictions-dir predictions --model my-model
  bash evaluation/run.sh metrics my-model
  bash evaluation/run.sh report my-model
)
```

## 4. Results

| Method | Score report |
| --- | --- |
| BAGEL-SFT | `outputs/evaluation/reports/scores_by_model.csv` |
| Your predictions | `outputs/external/reports/scores_by_model.csv` |

**Avg6** averages the [six metrics](benchmarker_metrics/README.md#how-scores-are-computed).
Each of the seven tasks has equal weight.

See [Advanced evaluation](advanced.md) for subsets, model comparisons and validation.

# Evaluate MindView

After [preparation](#1-preparation), choose [BAGEL](#2-evaluate-bagel) or [your own predictions](#3-evaluate-your-own-predictions).

<a name="download-mindview-bench"></a>

## 1. Preparation

Set up the [evaluation environment](../docs/installation.md#evaluation).
From the repository root, download and extract [MindView-Bench](https://huggingface.co/datasets/wangyanbo/MindView-Bench).

```bash
conda activate mindview
hf download wangyanbo/MindView-Bench --repo-type dataset \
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

<a name="2-evaluate-bagel-sft"></a>

## 2. Evaluate BAGEL

Install the [BAGEL dependencies](../docs/installation.md#bagel) and
download the [base model](benchmark_runner/README.md#bagel-and-bagel-sft).
Run the following command to generate and score all 1,500 predictions.

```bash
bash evaluation/run.sh all bagel
```

For BAGEL-SFT, set up the [SFT weights](benchmark_runner/README.md#bagel-and-bagel-sft)
and replace `bagel` with `bagel-sft-final`.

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
| BAGEL | `outputs/evaluation/reports/bagel/scores_by_model.csv` |
| Your predictions | `outputs/external/reports/my-model/scores_by_model.csv` |

**Overall** is the mean of the [six metrics](benchmarker_metrics/README.md#how-scores-are-computed).
Each of the seven tasks has equal weight.

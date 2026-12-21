# Score generated views

Use the same four checkpoints for every model. For images generated outside
this repository, follow [Evaluate your own predictions](../README.md#evaluate-images-generated-outside-this-repository).

<a name="installation"></a>
<a name="obtain-metric-checkpoints"></a>

## 1. Download checkpoints

Set up the [evaluation environment](../../docs/installation.md#evaluation),
then run these commands from the repository root.

```bash
conda activate mindview
hf download openai/clip-vit-large-patch14 --local-dir models/clip-vit-large-patch14
hf download facebook/dinov2-large --local-dir models/dinov2-large
hf download Qwen/Qwen3-VL-30B-A3B-Instruct --local-dir models/Qwen3-VL-30B-A3B-Instruct
hf download facebook/VGGT-1B config.json model.safetensors --local-dir models/VGGT-1B
```

If your checkpoints are elsewhere, update the [model paths](../../config.env.example)
in `config.env`.

## 2. Run evaluation

After [generation](../benchmark_runner/README.md#2-generate-images), score the images
with the same `config.env`. Skip this step if you used `run.sh all`.

```bash
export CONFIG_FILE="$PWD/config.env"
bash evaluation/run.sh metrics bagel-sft-final
bash evaluation/run.sh report bagel-sft-final
```

For another generator, replace `bagel-sft-final` in both commands with its model ID.

<a name="how-scores-are-computed"></a>

## 3. Evaluation metrics

| Metric | What it measures | Evaluator |
| --- | --- | --- |
| DINO-I | Visual similarity to the target image | DINOv2 |
| Semantic | Whether objects and their relationships match the target | Qwen3-VL |
| Spatial | Agreement with the target viewpoint and scene layout | Qwen3-VL |
| Quality | Visual coherence and rendering defects in the prediction alone | Qwen3-VL |
| RScore | Camera rotation accuracy | VGGT |
| TScore | Camera position accuracy | VGGT |

**Avg6** is the mean of these six scores. Each score gives equal weight to the
seven tasks. CLIP-I is reported separately.

<details>
<summary>Score calculation</summary>

DINO-I is cosine similarity between image features multiplied by 100.
Qwen3-VL rates each dimension from 0 to 10. The report multiplies each rating by 10.

VGGT uses ten reference images to compare the predicted and target camera poses.
Sensor depth sets the translation scale in meters. The generator still sees
only the input views for the selected setting.

```text
RScore = 100 × clip(1 − rotation_error_deg / 60, 0, 1)
TScore = 100 × clip(1 − translation_error_m / 2, 0, 1)
```

Compute each score per image, average within each task, then average the seven task means.

</details>

<a name="reports-and-resume"></a>

## 4. Results

Each model has its own folder under `outputs/evaluation/reports/`.
To compare two models you've already scored, run

```bash
bash evaluation/run.sh report bagel bagel-sft-final
```

Open `outputs/evaluation/reports/bagel+bagel-sft-final/scores_by_model.csv`.
Use the full-precision CSV for analysis and `.paper.csv` for rounded values.

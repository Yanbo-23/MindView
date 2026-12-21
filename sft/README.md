# Fine-tune BAGEL on MindView

Fine-tune BAGEL on 20,000 [MindView-Train](https://huggingface.co/datasets/wangyanbo/MindView-Train)
examples for 10,000 steps. The default run requires **8 BF16-capable GPUs**
and **1,300 GiB of free disk space** for checkpoints.

For inference, follow the [BAGEL setup guide](../evaluation/benchmark_runner/README.md#bagel-and-bagel-sft)
to use the [published weights](https://huggingface.co/wangyanbo/MindView-BAGEL-SFT).

## 1. Preparation

[Install the BAGEL dependencies](../docs/installation.md#bagel), then run these commands
from the repository root to download the base model and prepare the training data.

```bash
conda activate mindview
hf download ByteDance-Seed/BAGEL-7B-MoT --local-dir models/BAGEL-7B-MoT
hf download wangyanbo/MindView-Train --repo-type dataset \
  --local-dir resources/MindView-Train
python resources/MindView-Train/scripts/prepare_data.py \
  --repo resources/MindView-Train --output resources/data
```

Copy the default paths into `config.env`. Edit them only if your files are elsewhere.

```bash
cp -n config.env.example config.env
export CONFIG_FILE="$PWD/config.env"
```

To check model files and image paths on CPU, run `bash sft/run.sh --check-images --dry-run`.

## 2. Training

```bash
bash sft/run.sh
```

Rerun the same command to resume from the latest complete checkpoint.
In a new shell, activate `mindview` and export `CONFIG_FILE` again.
Use a new `--output-root` if you change training settings.

## 3. Checkpoints

Training saves checkpoints in `outputs/sft/checkpoints/` and logs in `outputs/sft/logs/`.
The published EMA weights are for inference only.
To [evaluate your model](../evaluation/README.md#2-evaluate-bagel-sft), update this
line in `config.env` to use the final EMA weights.

```bash
BAGEL_SFT_FINAL_CHECKPOINT="$PWD/outputs/sft/checkpoints/0009999/ema.safetensors"
```

[BAGEL license](LICENSE)

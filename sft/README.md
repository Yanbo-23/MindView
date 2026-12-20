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

To [check the model files and image paths](reference.md#data-checks) on CPU
before training, you can run `bash sft/run.sh --check-images --dry-run`.

## 2. Training

```bash
bash sft/run.sh
```

Run the same command to [resume from the latest complete checkpoint](reference.md#resuming-training).
In a new shell, activate `mindview` and export `CONFIG_FILE` again.

<details>
<summary>Training recipe</summary>

Each example pairs six ordered views and an instruction with a target image.
Only the target image contributes to the diffusion loss.

| Setting | Default |
| --- | --- |
| Data | 20,000 examples, no resampling, original image bytes and view order |
| Images | Center-square crop, VAE 512×512 (stride 16), ViT 518×518 (stride 14) |
| Updates | One node, eight GPUs, 10,000 optimizer updates, gradient accumulation 1, one data worker per rank |
| Packing | One packed sequence per rank, target and preferred buffer 8,192 tokens, maximum sample and pack 16,384 tokens, buffer size 50 |
| Optimizer | AdamW, learning rate `1e-5`, betas `(0.9, 0.95)`, epsilon `1e-15`, weight decay 0, gradient clipping 0.5 |
| Schedule | 200 linear warmup steps, then cosine decay to `1e-6` |
| EMA and diffusion | EMA decay 0.9995 after each update, timestep shift 4.0 |
| Parameters | Train the LLM and understanding expert. Freeze the VAE and ViT. Enable both visual branches. |
| Loss | Target VAE prediction MSE. No text, VAE or ViT conditioning dropout. |
| Seeds | Global and data seeds 42, rank seed `42 * world_size + rank` (336–343), dataset shuffle seed 0 |
| Execution | CUDA BF16 autocast, FSDP `FULL_SHARD`, no CPU offload, save every 2,000 steps and at the end |

Each example exceeds the 8,192-token packing target, so each GPU processes one
example per update. The default run covers four passes over the training set.
The trainer skips examples above 16,384 tokens. Other image layouts can change
the effective batch size.

</details>

## 3. Checkpoints

Training saves checkpoints in `outputs/sft/checkpoints/` and logs in `outputs/sft/logs/`.
To [evaluate your model](../evaluation/README.md#2-evaluate-bagel-sft), update this
line in `config.env` to use the final EMA weights.

```bash
BAGEL_SFT_FINAL_CHECKPOINT="$PWD/outputs/sft/checkpoints/0009999/ema.safetensors"
```

[Custom runs](reference.md#custom-runs) · [CPU tests](reference.md#cpu-tests) · [BAGEL license](LICENSE)

# Installation

Run all commands from the repository root. Start with the evaluation environment
and install any optional dependencies in the same environment.

## Evaluation

```bash
conda env create -f environment.yml
conda activate mindview
```

This installs Python 3.10, the Hugging Face CLI (`hf`) and all six metrics.
To [evaluate your own predictions](../evaluation/README.md#evaluate-images-generated-outside-this-repository),
download [MindView-Bench](../evaluation/README.md#download-mindview-bench) and
the [metric checkpoints](../evaluation/benchmarker_metrics/README.md#obtain-metric-checkpoints).
No additional packages are needed.

## BAGEL

For [generation](../evaluation/benchmark_runner/README.md#bagel-and-bagel-sft),
[fine-tuning](../sft/README.md) or [spatial understanding](../understanding/README.md),
install the BAGEL dependencies in `mindview`.

```bash
pip install -r sft/requirements.txt
```

The prebuilt FlashAttention wheel targets Linux x86_64. Use a BF16-capable GPU
and an NVIDIA driver compatible with CUDA 12.4. Reproducing the full training
run requires eight GPUs and 1,300 GiB of free disk space for checkpoints.

## MindCue

Install MoGe-2 and SAM 3 in `mindview`. The evaluation environment already includes VGGT.

```bash
pip install -r mindcue/requirements.txt
```

The MindCue view selection code is pending release.

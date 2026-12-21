# Installation

Run all commands from the repository root. Create `mindview` once, then add
BAGEL or MindCue dependencies as needed.

## Evaluation

The base Conda environment lets you [score your predictions](../evaluation/README.md#evaluate-images-generated-outside-this-repository)
with all six metrics.

```bash
conda env create -f environment.yml
conda activate mindview
```

## BAGEL

With [`mindview`](#evaluation) active, install the dependencies for
[generation](../evaluation/benchmark_runner/README.md#bagel-and-bagel-sft),
[fine-tuning](../sft/README.md) or [spatial understanding](../understanding/README.md).

```bash
pip install -r sft/requirements.txt
```

## MindCue

Add MoGe-2 and SAM 3 for view selection.

```bash
pip install -r mindcue/requirements.txt
```

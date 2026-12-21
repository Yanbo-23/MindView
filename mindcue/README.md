# MindCue

MindCue keeps the six core views and selects extra images that cover the requested viewpoint.
It uses MoGe-2 to estimate scene scale from the input images.

## 1. Select views

[Prepare MindView-Bench and the metric checkpoints](../evaluation/README.md#1-preparation),
then [request access to SAM 3](https://huggingface.co/facebook/sam3).

Once you have access, run these commands from the repository root.

```bash
conda activate mindview
pip install -r mindcue/requirements.txt
hf auth login
hf download microsoft/moge-2-vits-normal model.pt --local-dir models/moge-2-vits-normal
hf download facebook/sam3 sam3.pt --local-dir models/sam3
python -m mindcue
```

## 2. Evaluate BAGEL and BAGEL-SFT

[Set up both models](../evaluation/benchmark_runner/README.md#bagel-and-bagel-sft),
then evaluate them on the same views saved in `outputs/mindcue/contexts.jsonl`.

```bash
bash mindcue/evaluate.sh
```

Results are saved in `outputs/mindcue/reports/bagel+bagel-sft-final/scores_by_model.csv`.

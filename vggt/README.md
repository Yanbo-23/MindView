# VGGT for MindView

MindView uses VGGT to estimate camera rotation and translation from the
reference views, target photo and prediction. See the
[scoring guide](../evaluation/benchmarker_metrics/README.md#how-scores-are-computed)
for the two scores.

Follow the [metrics setup](../evaluation/benchmarker_metrics/README.md#installation)
to install PyTorch, torchvision, OpenCV and this package together.
If the dependencies are already installed, run this from the repository root.

```bash
.venv/metrics/bin/python -m pip install --no-deps -e vggt
```

Set `VGGT_PYTHON` to the metrics interpreter and `VGGT_MODEL_PATH` to the
[checkpoint directory](../evaluation/benchmarker_metrics/README.md#obtain-metric-checkpoints).
The [VGGT license](LICENSE.txt) applies to the model code.

# VGGT for MindView

MindView uses VGGT to estimate camera rotation and translation from the
reference views, target photo and prediction. See the
[scoring guide](../evaluation/benchmarker_metrics/README.md#how-scores-are-computed)
for the two scores.

The [`mindview` Conda environment](../docs/installation.md#evaluation)
includes this package. Set `VGGT_MODEL_PATH` to the
[checkpoint directory](../evaluation/benchmarker_metrics/README.md#obtain-metric-checkpoints).
The [VGGT license](LICENSE.txt) applies to the model code.

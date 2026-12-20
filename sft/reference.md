# BAGEL training reference

For the default run, follow the [training guide](README.md).
Run commands from the repository root in the `mindview` environment.

## Custom runs

Complete [preparation](README.md#1-preparation) first. For custom paths, edit
`BAGEL_MODEL_PATH`, `TRAINING_JSONL`, `SCANNET_ROOT`, `SCANNETPP_ROOT` and
`ARKITSCENES_ROOT` in `config.env`. Use `BAGEL_PYTHON` to select a Python interpreter.

Run `bash sft/run.sh --help` for all options. To check a smaller dataset,
replace the example path below with a JSONL file containing eight training
records. The launcher computes its checksum and checks for overlap with
MindView-Bench. Remove `--dry-run` to start a two-step run.

```bash
bash sft/run.sh --training-jsonl /path/to/small-shot6.jsonl \
  --expected-rows 8 --snapshot-sha256 auto \
  --gpus 0 --nproc-per-node 1 --total-steps 2 --warmup-steps 0 \
  --save-every 1 --output-root "$PWD/outputs/sft-short" --dry-run
```

For multiple nodes, launch once per node with shared inputs and output paths.
Set `--nnodes`, `--node-rank`, `--master-addr` and `--master-port`.
With `HYBRID_SHARD`, the product of `--num-shard` and `--num-replicate`
must equal the world size.

## Data checks

MindView-Train contains 104,716 RGB images in 58 archives (15.3 GB).
The preparation script verifies each archive before extraction. To verify
the download without extracting it, replace `--output resources/data` with
`--verify-only`. MindView-Train and [MindView-Bench](../evaluation/README.md#download-mindview-bench)
use different scenes and can share `resources/data/`.

Run `bash sft/run.sh --check-images --dry-run` to check the model files,
verify every RGB path and print the training command. For the published data,
expect 20,000 rows, 3,406 scenes and zero overlap with the benchmark.

The launcher checks the training JSONL against SHA256
`24d973dc5b2f967d105a6f2a55f46d8f2b0c2d5b262dbd785a60e10ee84627d5`.
Rows use `mindview_bagel_single_shot_v1` with `shot=6`. The six paths in
`contexts["6"]` and the separate `target_image` are relative to the corresponding
dataset root. The anchor comes first when present. The loader rejects duplicate
records, repeated source examples and targets included among the inputs.

## Resuming training

Set `SFT_OUTPUT_ROOT` to choose a different output directory. Use a new directory
if you change settings recorded in `run_spec.json` or `mindview_sft.json`.
A complete checkpoint has a `_SUCCESS` marker, both model files, scheduler and
data state, and all optimizer shards. Five checkpoints require about 1.09 TiB.

The [published weights](https://huggingface.co/wangyanbo/MindView-BAGEL-SFT)
contain 1,223 EMA tensors converted from FP32 to BF16. They omit optimizer,
scheduler and data state. Use a complete training checkpoint to resume.
For inference, keep `BAGEL_MODEL_PATH` pointed at the base model.

| File | Bytes | SHA256 |
| --- | ---: | --- |
| `ema.safetensors` | 29,214,685,336 | `504eb0958540b4873623e87eae8a971e9af545117ad0b4eb240e8400935143ac` |

## CPU tests

```bash
python -m pip install -r sft/requirements-dev.txt
(cd sft && python -m pytest)
```

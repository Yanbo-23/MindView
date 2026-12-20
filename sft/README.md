# Fine-tune BAGEL on MindView

Each example contains six ordered views, an instruction and one target image.
The views and text condition the model. Only the target image contributes to
the diffusion loss.

For inference, [download the published EMA](../evaluation/benchmark_runner/README.md#bagel-and-bagel-sft)
and skip training. To reproduce training, plan for **eight BF16-capable GPUs**
and **1,300 GiB free disk space** for checkpoints.

## Prepare the data

From the repository root, [install the BAGEL dependencies](../docs/installation.md#bagel)
and [download the BAGEL base model](../evaluation/benchmark_runner/README.md#bagel-and-bagel-sft).
Download [MindView-Train](https://huggingface.co/datasets/wangyanbo/MindView-Train)
with the Hugging Face CLI. The 15.3 GB snapshot includes 20,000 examples from
3,406 scenes and 104,716 RGB images in 58 archives.

```bash
hf download wangyanbo/MindView-Train --repo-type dataset \
  --revision c838213f3358013345b5352fdef71a76dfb0d222 \
  --local-dir resources/MindView-Train
python resources/MindView-Train/scripts/prepare_data.py \
  --repo resources/MindView-Train --output resources/data
```

The script verifies the archives before extraction. Use `--verify-only` in
place of `--output resources/data` to check the files without extracting them.
Train and [Bench](../evaluation/README.md#download-mindview-bench) use different scenes and
can share `resources/data/`.

## Check the inputs

```bash
cp -n config.env.example config.env
export CONFIG_FILE="$PWD/config.env"
```

If you use custom paths, edit `BAGEL_PYTHON`, `BAGEL_MODEL_PATH`, `TRAINING_JSONL`
and the three image roots in `config.env` before running the check.

```bash
bash sft/run.sh --check-images --dry-run
```

The CPU check looks for model
files, verifies each RGB path and prints the training command. Check for
20,000 rows, 3,406 scenes and zero overlap with the benchmark.

The launcher checks the training JSONL against SHA256
`24d973dc5b2f967d105a6f2a55f46d8f2b0c2d5b262dbd785a60e10ee84627d5`.
Rows use `mindview_bagel_single_shot_v1` with `shot=6`. The six paths in
`contexts["6"]` and the separate `target_image` are relative to the corresponding
dataset root. The anchor comes first when present. The loader rejects duplicate
records, repeated source examples and targets included among the inputs.

## Train and resume

```bash
bash sft/run.sh
```

By default the launcher writes logs and checkpoints to `outputs/sft/`.
Set `SFT_OUTPUT_ROOT` to choose a different directory. Run the same command to
resume. A complete checkpoint has a `_SUCCESS` marker, both model files,
scheduler and data state, and all optimizer shards. Five checkpoints require
about 1.09 TiB.

Use a new output directory if the settings in `run_spec.json` or
`mindview_sft.json` change. To evaluate the final model, set
`BAGEL_SFT_FINAL_CHECKPOINT` to `$PWD/outputs/sft/checkpoints/0009999/ema.safetensors`
and keep `BAGEL_MODEL_PATH` pointed at the base model.

## Training recipe

The table lists the defaults for `bash sft/run.sh`. Check the dry-run output
for any overrides from your shell or config.

| Setting | Value |
| --- | --- |
| Data | 20,000 examples, six views each, no resampling |
| Images | Center-square crop, VAE 512×512, stride 16, ViT 518×518, stride 14, original image bytes and context order |
| Updates | One node, eight GPUs, 10,000 optimizer updates, gradient accumulation 1, one data worker per rank |
| Packing | One packed sequence per rank, target/prefer-buffer 8,192 tokens, maximum sample/pack 16,384, buffer size 50 |
| Optimizer | AdamW, `lr=1e-5`, betas `(0.9, 0.95)`, epsilon `1e-15`, weight decay 0, gradient clipping 0.5 |
| Schedule | 200 linear warmup updates, then cosine to `min_lr=1e-6` over the fixed 10,000 updates |
| EMA / diffusion | EMA decay 0.9995 after each optimizer update, timestep shift 4.0 |
| Trainable parameters | VAE and ViT frozen, LLM and understanding expert trainable, both visual branches enabled |
| Loss / conditioning | Target VAE prediction MSE, contexts and prompt have no supervised loss, all text/VAE/ViT condition-dropout probabilities 0 |
| Randomness | `global_seed=42`, actual rank seed `42 * world_size + rank` (336–343 by default), `data_seed=42`, dataset `shuffle_seed=0` |
| Execution | CUDA BF16 autocast, FSDP FULL_SHARD, no CPU offload, save every 2,000 updates and after the final update |

Each six-view example exceeds the packing target of 8,192 tokens.
Each rank therefore processes one example per update. Eight ranks and
10,000 updates consume 80,000 examples, equivalent to four passes over the training set.
The trainer skips examples above the 16,384-token limit. Other image layouts
can change the effective batch size.

### Custom runs

Use `bash sft/run.sh --help` for all options. To check a separate eight-row
dataset on one rank, supply its path and row count. The launcher computes
the checksum with `--snapshot-sha256 auto` and still checks for overlap with
the benchmark. Remove `--dry-run` to train.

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

## Published weights

The [inference checkpoint](https://huggingface.co/wangyanbo/MindView-BAGEL-SFT)
contains 1,223 EMA tensors converted from FP32 to BF16. It omits optimizer,
scheduler and data state. Use a complete training checkpoint to resume.

| File | Bytes | SHA256 |
| --- | ---: | --- |
| `ema.safetensors` | 29,214,685,336 | `504eb0958540b4873623e87eae8a971e9af545117ad0b4eb240e8400935143ac` |

## CPU tests

```bash
python -m pip install -r sft/requirements-dev.txt
(cd sft && python -m pytest)
```

BAGEL is distributed under the [Apache-2.0 license](LICENSE).

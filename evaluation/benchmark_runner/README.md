# Generate views

Run these commands from the repository root. For BAGEL-SFT, see the
[benchmark instructions](../../README.md#2-run-evaluation). For other generators, see
[model paths](#obtain-generation-resources) and [API models](#api-models).

## BAGEL and BAGEL-SFT

Use Python 3.10 with a CUDA toolkit compatible with PyTorch. Build
FlashAttention after installing PyTorch. For an existing environment, use
its Python executable in place of `.venv/bagel/bin/python`.

```bash
python3.10 -m venv .venv/bagel
.venv/bagel/bin/python -m pip install -r evaluation/requirements-bagel.txt
.venv/bagel/bin/python -m pip install flash_attn==2.5.8 --no-build-isolation
```

Both variants use the [base model](https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT)
for its configuration, tokenizer and VAE. The second download supplies
[MindView's fine-tuned weights](https://huggingface.co/wangyanbo/MindView-BAGEL-SFT).
Skip it for base BAGEL or training from scratch.

```bash
hf download ByteDance-Seed/BAGEL-7B-MoT \
  --revision 5019f57d168e5816e8f3f701b17cc816bb7cf24b \
  --local-dir models/BAGEL-7B-MoT
hf download wangyanbo/MindView-BAGEL-SFT ema.safetensors \
  --revision b38fa540324242d500d2dd9b0543840d0df96ced \
  --local-dir models/MindView-BAGEL-SFT
```

Set `BAGEL_MODEL_PATH` to the base directory and `BAGEL_SFT_FINAL_CHECKPOINT`
to the EMA **file**. The [template](../../config.env.example) uses these paths.
Continue to [metric setup](../benchmarker_metrics/README.md#installation)
to score images, or generate both variants with the command below after
downloading [MindView-Bench](../README.md#download-mindview-bench).

```bash
cp -n config.env.example config.env
CONFIG_FILE="$PWD/config.env" bash evaluation/run.sh generate bagel bagel-sft-final
```

The default uses 50 diffusion steps, seed 42, text guidance 4, image guidance 2
and timestep shift 3. It saves 512 × 512 predictions and targets. Use
`NUM_GPUS` for local workers or set `CUDA_VISIBLE_DEVICES` to list the GPUs.

## Obtain generation resources

Pass a model ID to `bash evaluation/run.sh generate MODEL`. With no model ID
the launcher selects all twelve models, including the four API models.
Install each model's dependencies in its own environment.

| Model ID | Weights and code | Settings |
|---|---|---|
| `bagel`, `bagel-sft-final` | [BAGEL base](https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT/tree/5019f57d168e5816e8f3f701b17cc816bb7cf24b), [published SFT EMA and instructions](../../sft/README.md) | `BAGEL_MODEL_PATH`, SFT also needs `BAGEL_SFT_FINAL_CHECKPOINT` |
| `flux2` | [FLUX.2-klein-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/tree/92196c8e11f7b6cf2b7493e037d8c5345c559216) | `FLUX_MODEL_PATH` |
| `qwen-image-edit-2511` | [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9) | `QWEN_MODEL_PATH` |
| `emu3.5` | [Official code and installation](https://github.com/baaivision/Emu3.5), [Emu3.5 weights](https://huggingface.co/BAAI/Emu3.5), [vision tokenizer](https://huggingface.co/BAAI/Emu3.5-VisionTokenizer) | `EMU3P5_REPO_PATH`, `EMU3P5_MODEL_PATH`, `EMU3P5_VQ_PATH`, optional `EMU3P5_TOKENIZER_PATH` |
| `sensenova-u1` | [Official code and installation](https://github.com/OpenSenseNova/SenseNova-U1), [U1 weights](https://huggingface.co/sensenova/SenseNova-U1-8B-MoT/tree/bfa9b436503cb8aed4f2bc60e3236710cc77468d) | `SENSENOVA_REPO_PATH`, `SENSENOVA_U1_MODEL_PATH` |
| `sensenova-u1.5` | Same official runtime, [U1.5 weights](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT/tree/9feeeab8a2792514d109cd34589342a2cc1d4ab2) | `SENSENOVA_REPO_PATH`, `SENSENOVA_U15_MODEL_PATH` |
| `dreamomni2` | [Download instructions](#dreamomni2) | `DREAMOMNI2_REPO_PATH`, `DREAMOMNI2_MODEL_PATH`, `DREAMOMNI2_FLUX_PATH` |

Download a specific version with `hf download MODEL_ID --revision COMMIT --local-dir DIRECTORY`.
For gated repositories such as FLUX.2, request access and sign in with `hf auth login`.

- FLUX.2 and Qwen Image Edit use `evaluation/requirements-diffusion.txt`.
  Set `FLUX_PYTHON` and `QWEN_IMAGE_PYTHON` to their interpreters.
- Emu3.5 needs a checkout that provides `configs.test_x2i_common`, `inference`,
  `src.utils.model_utils` and `src.utils.vis_proto`. Set `EMU3P5_PYTHON`.
- Both SenseNova variants use `SENSENOVA_PYTHON`.

Qwen Image Edit and Emu3.5 use the anchor and a contact sheet. DreamOmni2
uses the individual views in order. See [Context Scaling](../context_scaling/README.md)
for experiments with other view counts.

## DreamOmni2

Set `DREAMOMNI2_REPO_PATH` to the [upstream checkout](https://github.com/JIA-Lab-research/DreamOmni2/blob/b0b98e03bfc95c2bf0f27a5f9ca33d9b16a525b5/inference_gen.py).
Install its dependencies and `evaluation/requirements-dreamomni2.txt` in
the environment selected by `DREAMOMNI2_PYTHON`.

```bash
git clone https://github.com/JIA-Lab-research/DreamOmni2 models/DreamOmni2-code
git -C models/DreamOmni2-code checkout b0b98e03bfc95c2bf0f27a5f9ca33d9b16a525b5
```

| Path | Model revision |
| --- | --- |
| `DREAMOMNI2_MODEL_PATH` (contains `vlm-model/` and `gen_lora/`) | `xiabs/DreamOmni2@38eb68e8f546bec36680180fd922e61b7112a7e1` |
| `DREAMOMNI2_FLUX_PATH` | `black-forest-labs/FLUX.1-Kontext-dev@24e9dedc4ef646698dc8eb4e18ae2cec3c9fea0d` |

With these paths unset, the adapter looks for the same revisions in the local cache.
[The adapter](benchmark/dreamomni_runtime.py) appends ` It is generation task.`
and limits deterministic prompt refinement to 4,096 tokens. Generation uses
LoRA weight 1, 30 steps, guidance 3.5 and a 1024 × 1024 canvas. Pixel-level
agreement with the original experiment is unverified.
See the [license](../third_party/dreamomni2/LICENSE) and
[adapter notice](../third_party/dreamomni2/NOTICE.md).

## API models

Install `evaluation/requirements-api.txt` in `API_PYTHON`. Export the key as
`OPENAI_API_KEY` or set `API_KEY_ENV` to the name of another environment variable.
Use `API_NUM_WORKERS` to limit concurrent requests.

- `gpt-image-2` and `gpt-image-1.5` use the client's default endpoint when
  `API_BASE_URL` is empty.
- `nano-banana` and `nano-banana-pro` require a compatible gateway at
  `API_BASE_URL`. Logs use the internal name `nanobanna-pro` for the latter.

## Outputs and resume

Each run writes to `GENERATION_ROOT/<method>/<backend>_<RUN_TAG>/`. The tag
defaults to the input filename without `.jsonl`. Check `summary.json` for
failures and `generation_results.json` for image paths. `run_config.json`
records the input hash, options, generator code and local model file metadata.

Rerun the same command to resume. GPU assignment and worker count can change.
Use a fresh output directory if you change inputs, seed, model files or code.
The resume check uses file metadata for weights and does not hash every source image.

To add a generator, register a `BaseModel` in [models.py](benchmark/models.py).
Its `infer` method takes an `InferenceRequest` and returns a PIL image and metadata.
See [tasks.py](benchmark/tasks.py) for input checks and [data_paths.py](benchmark/data_paths.py)
for frame lookup.

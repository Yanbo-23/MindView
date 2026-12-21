# Generate views

Generate 1,500 views with BAGEL-SFT or [another model](#3-supported-models).
For generation and scoring in one run, see the [evaluation guide](../README.md#2-evaluate-bagel-sft).

<a name="bagel-and-bagel-sft"></a>

## 1. Preparation

[Install the BAGEL dependencies](../../docs/installation.md#bagel), then download
the [base model](https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT) and
[BAGEL-SFT weights](https://huggingface.co/wangyanbo/MindView-BAGEL-SFT)
from the repository root. For base BAGEL alone, skip the second download.

```bash
conda activate mindview
hf download ByteDance-Seed/BAGEL-7B-MoT --local-dir models/BAGEL-7B-MoT
hf download wangyanbo/MindView-BAGEL-SFT ema.safetensors \
  --local-dir models/MindView-BAGEL-SFT
```

## 2. Generate images

[Download and extract MindView-Bench](../README.md#download-mindview-bench).
Generation alone does not need the metric checkpoints.

```bash
cp -n config.env.example config.env
export CONFIG_FILE="$PWD/config.env"
bash evaluation/run.sh generate bagel-sft-final
```

Use `bagel` for the base model or `bagel bagel-sft-final` for both.
**Specify a model ID.** Otherwise the launcher selects all 12 models by
default, including four API models.

<a name="obtain-generation-resources"></a>

## 3. Supported models

Set the paths for your model in `config.env`, then use its ID in the
[generation command](#2-generate-images).

<details>
<summary>BAGEL and BAGEL-SFT</summary>

- `bagel` uses the base directory at `BAGEL_MODEL_PATH`.
- `bagel-sft-final` also needs `BAGEL_SFT_FINAL_CHECKPOINT` pointing to `ema.safetensors`.

The [default paths](../../config.env.example) match the downloads above.
Both models use 50 steps, seed 42, text guidance 4, image guidance 2 and timestep shift 3.

</details>

<details>
<summary>FLUX.2 and Qwen Image Edit</summary>

Install [the diffusion dependencies](../requirements-diffusion.txt) in the model's environment.

| Model ID | Weights | Python interpreter |
| --- | --- | --- |
| `flux2` | [FLUX.2-klein-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) → `FLUX_MODEL_PATH` | `FLUX_PYTHON` |
| `qwen-image-edit-2511` | [Qwen Image Edit](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) → `QWEN_MODEL_PATH` | `QWEN_IMAGE_PYTHON` |

For gated weights, request access and run `hf auth login`.

</details>

<details>
<summary>Emu3.5 and SenseNova</summary>

| Model ID | Setup | Weights |
| --- | --- | --- |
| `emu3.5` | [Emu3.5](https://github.com/baaivision/Emu3.5), `EMU3P5_REPO_PATH`, `EMU3P5_PYTHON` | [Model](https://huggingface.co/BAAI/Emu3.5) → `EMU3P5_MODEL_PATH`, [vision tokenizer](https://huggingface.co/BAAI/Emu3.5-VisionTokenizer) → `EMU3P5_VQ_PATH` |
| `sensenova-u1` | [SenseNova](https://github.com/OpenSenseNova/SenseNova-U1), `SENSENOVA_REPO_PATH`, `SENSENOVA_PYTHON` | [U1](https://huggingface.co/sensenova/SenseNova-U1-8B-MoT) → `SENSENOVA_U1_MODEL_PATH` |
| `sensenova-u1.5` | Same setup as U1 | [U1.5](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT) → `SENSENOVA_U15_MODEL_PATH` |

</details>

<a name="dreamomni2"></a>
<details>
<summary>DreamOmni2</summary>

For `dreamomni2`, install the [upstream code](https://github.com/JIA-Lab-research/DreamOmni2/tree/b0b98e03bfc95c2bf0f27a5f9ca33d9b16a525b5)
and [dependencies](../requirements-dreamomni2.txt) in the environment selected by `DREAMOMNI2_PYTHON`.

- `DREAMOMNI2_REPO_PATH` points to the upstream checkout.
- `DREAMOMNI2_MODEL_PATH` points to [DreamOmni2](https://huggingface.co/xiabs/DreamOmni2) with `vlm-model/` and `gen_lora/`.
- `DREAMOMNI2_FLUX_PATH` points to [FLUX.1 Kontext](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev).

Pixel-level agreement with the original experiment is unverified.
See the [adapter notice](../third_party/dreamomni2/NOTICE.md) and [license](../third_party/dreamomni2/LICENSE).

</details>

<a name="api-models"></a>
<details>
<summary>API models</summary>

Install [the API dependencies](../requirements-api.txt) in the environment selected
by `API_PYTHON`. Export `OPENAI_API_KEY` in your shell. Set `API_NUM_WORKERS`
to limit concurrent requests.

- `gpt-image-2` and `gpt-image-1.5` use the default endpoint unless you set `API_BASE_URL`.
- `nano-banana` and `nano-banana-pro` require a compatible gateway at `API_BASE_URL`.

</details>

<a name="outputs-and-resume"></a>

## 4. Results

The BAGEL-SFT example saves 512 × 512 images under
`outputs/evaluation/generations/bagel-sft-final/bagel_test/`.
Open `generation_results.json` for image paths and `summary.json` for failures.

Rerun the same command to resume. Set a new `OUTPUTS_ROOT` if you change
the inputs, weights or generation settings.

[Score the images](../benchmarker_metrics/README.md) · [Compare different view counts](../context_scaling/README.md)

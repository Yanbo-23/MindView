# Generate views

<a name="1-preparation"></a>
<a name="bagel-and-bagel-sft"></a>

## 1. BAGEL and BAGEL-SFT

Run these commands from the repository root in the [`mindview` environment](../../docs/installation.md#bagel).
[BAGEL-SFT](https://huggingface.co/wangyanbo/MindView-BAGEL-SFT) needs both downloads.
For [BAGEL](https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT) alone, run only the first.

```bash
hf download ByteDance-Seed/BAGEL-7B-MoT --local-dir models/BAGEL-7B-MoT
hf download wangyanbo/MindView-BAGEL-SFT ema.safetensors \
  --local-dir models/MindView-BAGEL-SFT
```

## 2. Generate images

For generation and scoring in one step, [run the full evaluation](../../README.md#2-run-evaluation).

<details>
<summary>Generate images without scoring</summary>

[Download and extract MindView-Bench](../README.md#download-mindview-bench).

```bash
cp -n config.env.example config.env
export CONFIG_FILE="$PWD/config.env"
bash evaluation/run.sh generate bagel-sft-final
```

For the base model, replace `bagel-sft-final` with `bagel`.
**Always specify a model ID.** The default runs all 12 models, including four API models.

<a name="outputs-and-resume"></a>
<a name="4-results"></a>

Rerun the command to resume. Use a new `OUTPUTS_ROOT` if you change the inputs, weights or settings.

[Score the images](../benchmarker_metrics/README.md) · [Compare different view counts](../context_scaling/README.md)

</details>

<a name="obtain-generation-resources"></a>
<a name="3-supported-models"></a>

## 3. Other models

Configure your model in [`config.env`](../../config.env.example) and replace
`bagel-sft-final` in the [generation command](#2-generate-images) with the model ID.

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

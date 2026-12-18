<div align="center">
  <h1>MindView: Benchmarking Generative Multi-View Spatial Intelligence</h1>
  <p><strong>Accepted at ICLR 2027</strong></p>
  <p>
    Yanbo Wang<sup>1,2</sup>, Siqi Luo<sup>3,2</sup>, Siyu Zhang<sup>4,2</sup>,
    Chenming Zhu<sup>5</sup>, Wenzhao Zheng<sup>6</sup>, Qian Yu<sup>2</sup>,
    Juncheng Yan<sup>1,2</sup>, Bin Fu<sup>2</sup>, Tai Wang<sup>2</sup>,
    Yu Qiao<sup>2</sup>, Yihao Liu<sup>2,†</sup>, Jiwen Lu<sup>1,†</sup>
  </p>
  <p>
    <sup>1</sup>Tsinghua University ·
    <sup>2</sup>Shanghai Artificial Intelligence Laboratory ·
    <sup>3</sup>Shanghai Jiao Tong University ·
    <sup>4</sup>Fudan University ·
    <sup>5</sup>The University of Hong Kong ·
    <sup>6</sup>University of California, Berkeley
  </p>
  <p><sup>†</sup>Corresponding authors</p>
  <p>
    <a href="https://yanbo-23.github.io/MindView/">🌐 Homepage</a> |
    <a href="https://arxiv.org/abs/2610.28622">📑 Paper</a> |
    <a href="https://huggingface.co/datasets/wangyanbo/MindView-Bench">🤗 Benchmark</a> |
    <a href="https://huggingface.co/datasets/wangyanbo/MindView-Train">🤗 Training data</a> |
    <a href="https://huggingface.co/wangyanbo/MindView-BAGEL-SFT">🧠 Checkpoint</a>
  </p>
</div>

<p align="center">
  <img src="assets/teaser.png" width="960" alt="MindView: seven tasks, six metrics, and representative results" />
</p>
<p align="center">Given six photos of a room, can a model show what the camera would see after a 30° turn to the left?</p>

## 🧭 Introduction

MindView tests whether a model can generate a new view of a scene from RGB
images and a spatial instruction. Some instructions specify a camera movement.
Others ask the model to find an object or infer a viewpoint from several clues.
The model sees neither camera poses nor depth maps. We compare its output with
a real photo taken from the requested viewpoint.

The benchmark covers **1,500 cases across 513 scenes** from ScanNet, ScanNet++
and ARKitScenes. Each case has three nested sets of input views (C3, C6, C10).
The standard evaluation uses six views. The context study runs the same cases
with all three sets, for 4,500 predictions per model.

## 📁 Where to start

| Goal | Guide |
| --- | --- |
| Evaluate BAGEL-SFT on 1,500 cases | [Set up and run C6](#download-resources) |
| Evaluate my own predictions | [Import predictions](evaluation/README.md#evaluate-images-generated-outside-this-repository) |
| Compare models or vary the number of views | [Evaluation protocols](evaluation/README.md#inputs-and-protocols) |
| Fine-tune BAGEL on 20,000 examples | [Training](sft/README.md) |
| Test spatial understanding | [SAT-v2, MMSI-Bench and MindCube-Tiny](understanding/README.md) |
| Inspect the six scores | [Metrics](evaluation/benchmarker_metrics/README.md) and [VGGT](vggt/README.md) |

## 🚀 Evaluate MindView

Run the commands from the repository root on Linux with Bash and Python 3.10.
You can check the 4,500 benchmark records and preview a ten-case sample
before downloading any images or weights.

```bash
bash evaluation/run.sh check
python evaluation/sample_subset.py --output-jsonl outputs/sample10/input.jsonl --dry-run
```

### Download resources

If `hf` is missing, install the Hugging Face CLI separately from the model
environments.

```bash
python3.10 -m venv .venv/download
.venv/download/bin/python -m pip install huggingface_hub
export PATH="$PWD/.venv/download/bin:$PATH"
```

Download [MindView-Bench](https://huggingface.co/datasets/wangyanbo/MindView-Bench)
and extract the RGB images and depth maps.

```bash
hf download wangyanbo/MindView-Bench --repo-type dataset \
  --revision f89c6d8342cb0ed5ff098115967e23813ec250ce \
  --local-dir resources/MindView-Bench
python resources/MindView-Bench/scripts/prepare_data.py \
  --repo resources/MindView-Bench --output resources/data
```

The script verifies the archives and extracts 14,276 RGB images and 14,276
depth maps. To verify the files without extracting them, replace `--output resources/data`
with `--verify-only`.

### Configure and run

For BAGEL-SFT, follow these two setup steps once. They use separate environments
because BAGEL and the Qwen judge need different versions of Transformers.

1. [Install BAGEL and download the base model and SFT weights](evaluation/benchmark_runner/README.md#bagel-and-bagel-sft).
2. [Install the scoring tools and download the four metric checkpoints](evaluation/benchmarker_metrics/README.md#installation).

The [configuration template](config.env.example) uses the paths in those guides.
Copy it once and adjust the paths for your installation. In a new shell,
repeat the `export` from the repository root.

```bash
cp -n config.env.example config.env
export CONFIG_FILE="$PWD/config.env"
```

**Already have a config?** The copy command keeps it. Values in `config.env`
override command-line environment variables. For the examples below, leave
the input, protocol and output overrides commented as in the template.

### Run C6

Start with [ten cases](evaluation/README.md#reproducible-ten-example-smoke-test)
to check your setup. For the full 1,500-case evaluation, run the following command.

```bash
INPUT_JSON="$PWD/resources/MindView-Bench/data/test.jsonl" \
VGGT_CANONICAL_JSON="$PWD/evaluation/data/merged_dataset_final.jsonl" \
REPORT_PROTOCOL=selected OUTPUTS_ROOT="$PWD/outputs/official_c6" \
bash evaluation/run.sh all bagel-sft-final
```

Read `outputs/official_c6/reports/scores_by_model.csv` for the overall score.
Each task has equal weight. **Avg6** averages DINO-I, Semantic, Spatial,
Quality, VGGT-RScore and VGGT-TScore.

The [context study](evaluation/README.md#run-existing-models) compares BAGEL and
BAGEL-SFT at three, six and ten views.

## 🧠 Train BAGEL-SFT

Follow the [training guide](sft/README.md) to download MindView-Train and
check the input images before launching the eight-GPU run. The model trains
for 10,000 updates. For evaluation alone, use the published EMA weights.

## 🧩 Three spatial-understanding benchmarks

The [understanding guide](understanding/README.md) covers the three datasets,
a CPU data check and the command to score all 2,350 responses.

## 🔔 Release checklist

- [x] MindView-Bench and MindView-Train
- [x] BAGEL-SFT training code and inference weights
- [x] Image generation, scoring and spatial understanding
- [ ] MindCue (training-free view selection, code pending)

## 📄 Validation and licenses

Each guide includes CPU tests for its workflow. GPU inference and training
require the corresponding models and data.

The repository uses the [MIT license](LICENSE). See the licenses for
[BAGEL](sft/LICENSE), [understanding](understanding/LICENSE) and
[VGGT](vggt/LICENSE.txt) and the [DreamOmni2 notice](evaluation/third_party/dreamomni2/NOTICE.md).
Datasets and downloaded weights have their own terms.

## 🔗 Citation

```bibtex
@misc{wang2026mindviewbenchmarkinggenerativemultiview,
  title={MindView: Benchmarking Generative Multi-View Spatial Intelligence},
  author={Wang, Yanbo and Luo, Siqi and Zhang, Siyu and Zhu, Chenming and Zheng, Wenzhao and Yu, Qian and Yan, Juncheng and Fu, Bin and Wang, Tai and Qiao, Yu and Liu, Yihao and Lu, Jiwen},
  year={2026},
  eprint={2610.28622},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2610.28622}
}
```

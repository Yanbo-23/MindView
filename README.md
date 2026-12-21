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

## 🧭 Introduction

**MindView** benchmarks **generative multi-view spatial intelligence**.
Models must integrate partial observations of a scene, infer a target viewpoint
from natural language, and generate a spatially consistent view of the same scene.

### 🏆 Leaderboard

| Open‑Source Models    |  Overall |   DINO‑I | Semantic |  Spatial |  Quality |   RScore |   TScore |
| :-------------------- | -------: | -------: | -------: | -------: | -------: | -------: | -------: |
| SenseNova-U1.5        | **51.3** | **58.0** | **52.8** | **42.6** |     69.7 | **41.7** |     43.2 |
| FLUX.2                |     49.3 |     52.2 |     49.5 |     39.4 | **80.4** |     35.5 |     38.6 |
| Qwen-Image-Edit-2511† |     47.9 |     52.4 |     49.2 |     38.6 |     69.5 |     37.2 |     40.3 |
| Emu3.5†               |     45.0 |     44.9 |     41.0 |     31.2 |     67.2 |     36.0 | **49.9** |
| SenseNova-U1          |     43.7 |     53.6 |     48.2 |     38.3 |     63.5 |     25.6 |     33.2 |
| BAGEL                 |     40.0 |     48.3 |     44.5 |     33.6 |     47.1 |     34.7 |     31.9 |
| DreamOmni2            |     40.0 |     41.7 |     36.0 |     28.8 |     65.5 |     25.2 |     42.7 |

| Closed‑Source Models  |  Overall |   DINO‑I | Semantic |  Spatial |  Quality |   RScore |   TScore |
| :-------------------- | -------: | -------: | -------: | -------: | -------: | -------: | -------: |
| GPT-Image-2           | **57.9** | **63.0** | **61.5** | **49.0** | **84.6** | **49.9** |     39.1 |
| Nano Banana Pro       |     53.4 |     60.0 |     57.2 |     45.4 |     80.0 |     38.8 |     39.0 |
| GPT-Image-1.5         |     53.3 |     58.8 |     58.9 |     46.3 |     82.2 |     39.9 |     33.5 |
| Nano Banana           |     49.7 |     56.5 |     54.0 |     41.7 |     66.2 |     39.0 | **40.7** |

*Best scores in each group are in bold. † denotes tiled input views.*

| Fine‑Tuned (Unranked) |  Overall |   DINO‑I | Semantic |  Spatial |  Quality |   RScore |   TScore |
| :-------------------- | -------: | -------: | -------: | -------: | -------: | -------: | -------: |
| BAGEL-SFT             |     64.4 |     68.0 |     71.0 |     57.1 |     61.8 |     61.7 |     66.5 |

<a name="installation"></a>

## 🛠️ Installation

Follow the [installation guide](docs/installation.md) to set up MindView for evaluation, BAGEL training and inference, or MindCue.

## 🚀 Evaluation

### 1. Preparation

- [Download MindView-Bench](evaluation/README.md#download-mindview-bench)
- [Download the metric checkpoints](evaluation/benchmarker_metrics/README.md#obtain-metric-checkpoints)
- [Download BAGEL](evaluation/benchmark_runner/README.md#bagel-and-bagel-sft) (generation only)

### 2. Run Evaluation

**Reproduce Leaderboard Results**

We use BAGEL as an example. See [other supported models](evaluation/benchmark_runner/README.md#3-other-models) for more options.

```bash
cp -n config.env.example config.env
export CONFIG_FILE="$PWD/config.env"

bash evaluation/run.sh all bagel
```

**Evaluate Your Own Predictions**

[Import and score your predictions](evaluation/README.md#evaluate-images-generated-outside-this-repository)
using one 512 × 512 RGB PNG per MindView-Bench sample.

### 3. Results

- BAGEL — `outputs/evaluation/reports/scores_by_model.csv`
- Your predictions — `outputs/external/reports/scores_by_model.csv`

## 🧠 Training

Follow the [training guide](sft/README.md) to fine-tune BAGEL on the 20,000
examples in MindView-Train. Training takes 10,000 updates on eight GPUs.
For evaluation alone, use the published EMA weights.

## 🧩 Spatial Understanding

Follow the [spatial understanding guide](understanding/README.md) to test
BAGEL-SFT on SAT-v2, MMSI-Bench and MindCube-Tiny.

## 🎯 MindCue

MindCue is a training-free method that selects additional views
to support target-view generation.

Follow the [MindCue guide](mindcue/README.md) to select views
and evaluate BAGEL and BAGEL-SFT.

## 📄 Licenses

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

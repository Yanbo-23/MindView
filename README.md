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

<a name="installation"></a>

## 🛠️ Installation

Create a Conda environment for MindView.

```bash
conda env create -f environment.yml
conda activate mindview
```

This is sufficient for downloading MindView-Bench and evaluating your own predictions.

For **BAGEL training and inference**, install the additional dependencies.

```bash
pip install -r sft/requirements.txt
```

For **MindCue**, install the dependencies for MoGe-2 and SAM 3.

```bash
pip install -r mindcue/requirements.txt
```

## 🚀 Evaluation

### 1. Preparation

- [Download MindView-Bench](evaluation/README.md#download-mindview-bench)
- [Download the metric checkpoints](evaluation/benchmarker_metrics/README.md#obtain-metric-checkpoints)
- [Download BAGEL-SFT](evaluation/benchmark_runner/README.md#bagel-and-bagel-sft) (generation only)

### 2. Run Evaluation

**Evaluate BAGEL-SFT**

```bash
cp -n config.env.example config.env
export CONFIG_FILE="$PWD/config.env"

bash evaluation/run.sh all bagel-sft-final
```

**Evaluate Your Own Predictions**

[Import and score your predictions](evaluation/README.md#evaluate-images-generated-outside-this-repository)
using one 512 × 512 RGB PNG per MindView-Bench sample.

### 3. Results

- BAGEL-SFT — `outputs/evaluation/reports/scores_by_model.csv`
- Your predictions — `outputs/external/reports/scores_by_model.csv`

## 🧠 Training

Follow the [training guide](sft/README.md) to fine-tune BAGEL on the 20,000
examples in MindView-Train. Training takes 10,000 updates on eight GPUs.
For evaluation alone, use the published EMA weights.

## 🧩 Spatial Understanding

Follow the [spatial understanding guide](understanding/README.md) to test
BAGEL-SFT on SAT-v2, MMSI-Bench and MindCube-Tiny. It includes a CPU data
check and the command to score all 2,350 responses.

## 🔔 Release Checklist

- [x] MindView-Bench and MindView-Train
- [x] BAGEL-SFT training code and inference weights
- [x] Image generation, scoring and spatial understanding
- [ ] MindCue (training-free view selection, code pending)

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

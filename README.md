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

<table>
  <thead>
    <tr align="right">
      <th align="left" width="190">Model</th>
      <th align="center">Access</th>
      <th>Overall</th> <th>DINO‑I</th> <th>Semantic</th> <th>Spatial</th> <th>Quality</th> <th>RScore</th> <th>TScore</th>
    </tr>
  </thead>
  <tbody align="right">
    <tr>
      <td align="left" nowrap>GPT-Image-2</td>
      <td align="center"><img src="assets/access-closed.svg" alt="Closed" align="absmiddle"></td>
      <td><b>57.9</b></td> <td><b>63.0</b></td> <td><b>61.5</b></td> <td><b>49.0</b></td> <td><b>84.6</b></td> <td><b>49.9</b></td> <td>39.1</td>
    </tr>
    <tr>
      <td align="left" nowrap>Nano Banana Pro</td>
      <td align="center"><img src="assets/access-closed.svg" alt="Closed" align="absmiddle"></td>
      <td>53.4</td> <td>60.0</td> <td>57.2</td> <td>45.4</td> <td>80.0</td> <td>38.8</td> <td>39.0</td>
    </tr>
    <tr>
      <td align="left" nowrap>GPT-Image-1.5</td>
      <td align="center"><img src="assets/access-closed.svg" alt="Closed" align="absmiddle"></td>
      <td>53.3</td> <td>58.8</td> <td>58.9</td> <td>46.3</td> <td>82.2</td> <td>39.9</td> <td>33.5</td>
    </tr>
    <tr>
      <td align="left" nowrap>SenseNova-U1.5</td>
      <td align="center"><img src="assets/access-open.svg" alt="Open" align="absmiddle"></td>
      <td>51.3</td> <td>58.0</td> <td>52.8</td> <td>42.6</td> <td>69.7</td> <td>41.7</td> <td>43.2</td>
    </tr>
    <tr>
      <td align="left" nowrap>Nano Banana</td>
      <td align="center"><img src="assets/access-closed.svg" alt="Closed" align="absmiddle"></td>
      <td>49.7</td> <td>56.5</td> <td>54.0</td> <td>41.7</td> <td>66.2</td> <td>39.0</td> <td>40.7</td>
    </tr>
    <tr>
      <td align="left" nowrap>FLUX.2</td>
      <td align="center"><img src="assets/access-open.svg" alt="Open" align="absmiddle"></td>
      <td>49.3</td> <td>52.2</td> <td>49.5</td> <td>39.4</td> <td>80.4</td> <td>35.5</td> <td>38.6</td>
    </tr>
    <tr>
      <td align="left">Qwen-Image-Edit-2511†</td>
      <td align="center"><img src="assets/access-open.svg" alt="Open" align="absmiddle"></td>
      <td>47.9</td> <td>52.4</td> <td>49.2</td> <td>38.6</td> <td>69.5</td> <td>37.2</td> <td>40.3</td>
    </tr>
    <tr>
      <td align="left" nowrap>Emu3.5†</td>
      <td align="center"><img src="assets/access-open.svg" alt="Open" align="absmiddle"></td>
      <td>45.0</td> <td>44.9</td> <td>41.0</td> <td>31.2</td> <td>67.2</td> <td>36.0</td> <td><b>49.9</b></td>
    </tr>
    <tr>
      <td align="left" nowrap>SenseNova-U1</td>
      <td align="center"><img src="assets/access-open.svg" alt="Open" align="absmiddle"></td>
      <td>43.7</td> <td>53.6</td> <td>48.2</td> <td>38.3</td> <td>63.5</td> <td>25.6</td> <td>33.2</td>
    </tr>
    <tr>
      <td align="left" nowrap>BAGEL</td>
      <td align="center"><img src="assets/access-open.svg" alt="Open" align="absmiddle"></td>
      <td>40.0</td> <td>48.3</td> <td>44.5</td> <td>33.6</td> <td>47.1</td> <td>34.7</td> <td>31.9</td>
    </tr>
    <tr>
      <td align="left" nowrap>DreamOmni2</td>
      <td align="center"><img src="assets/access-open.svg" alt="Open" align="absmiddle"></td>
      <td>40.0</td> <td>41.7</td> <td>36.0</td> <td>28.8</td> <td>65.5</td> <td>25.2</td> <td>42.7</td>
    </tr>
  </tbody>
</table>

<table>
  <thead>
    <tr align="right">
      <th align="left" width="190">Fine‑Tuned</th>
      <th align="center">Access</th>
      <th>Overall</th> <th>DINO‑I</th> <th>Semantic</th> <th>Spatial</th> <th>Quality</th> <th>RScore</th> <th>TScore</th>
    </tr>
  </thead>
  <tbody align="right">
    <tr>
      <td align="left" nowrap>BAGEL-SFT</td>
      <td align="center"><img src="assets/access-open.svg" alt="Open" align="absmiddle"></td>
      <td>64.4</td> <td>68.0</td> <td>71.0</td> <td>57.1</td> <td>61.8</td> <td>61.7</td> <td>66.5</td>
    </tr>
  </tbody>
</table>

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

- BAGEL — `outputs/evaluation/reports/bagel/scores_by_model.csv`
- Your predictions — `outputs/external/reports/my-model/scores_by_model.csv`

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

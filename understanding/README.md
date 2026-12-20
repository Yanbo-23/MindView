# Evaluate spatial understanding

Evaluate BAGEL-SFT on three benchmarks. A full run generates 2,350 responses.

| Benchmark | Questions | Responses |
| --- | ---: | ---: |
| SAT-v2 | 150 | 300 |
| MMSI-Bench | 1,000 | 1,000 |
| MindCube-Tiny | 1,050 | 1,050 |

SAT-v2 presents each question twice, with the answer options in their original
order and then in reverse order.

## 1. Preparation

[Install the BAGEL dependencies](../docs/installation.md#bagel) and
[download the base model and BAGEL-SFT weights](../evaluation/benchmark_runner/README.md#bagel-and-bagel-sft).
Run the following commands from the repository root.

```bash
conda activate mindview
cp -n config.env.example config.env
export CONFIG_FILE="$PWD/config.env"
```

Only MindCube-Tiny requires a separate download. Skip this step if you only need
SAT-v2 or MMSI-Bench.

```bash
hf download MLL-Lab/MindCube data.zip --repo-type dataset \
  --local-dir resources/understanding/MindCube
python -m zipfile -e resources/understanding/MindCube/data.zip \
  resources/understanding/MindCube
```

<details>
<summary>Download SAT-v2 and MMSI-Bench manually for offline evaluation</summary>

```bash
hf download array/SAT-v2 data/test-00000-of-00001.parquet --repo-type dataset \
  --local-dir resources/understanding/SAT-v2
hf download RunsenXu/MMSI-Bench MMSI_Bench.parquet --repo-type dataset \
  --local-dir resources/understanding/MMSI-Bench
```

Uncomment `SAT_V2_PARQUET` and `MMSI_PARQUET` in `config.env`, then omit
`--allow-download` from the commands below. See [custom paths](reference.md#custom-paths)
if your files are elsewhere.

</details>

## 2. Evaluation

Run all three benchmarks. `--allow-download` fetches SAT-v2 and MMSI-Bench
when their local paths are unset.

```bash
bash understanding/run.sh all --allow-download
```

To run one benchmark, replace `all` with `sat-v2`, `mmsi` or `mindcube-tiny`.

```bash
bash understanding/run.sh sat-v2 --allow-download
```

Rerun the same command to resume an interrupted evaluation.

<details>
<summary>Check the data, try a few questions or use multiple GPUs</summary>

Check the datasets on CPU without loading the model.

```bash
bash understanding/run.sh all --allow-download --prepare-only
```

Try five questions per benchmark. SAT-v2 generates ten responses.
These results go to `outputs/understanding/partial/limit_5/`.

```bash
bash understanding/run.sh all --allow-download --limit 5
```

Split the questions across two GPUs. Each GPU holds a full copy of the model.

```bash
bash understanding/run.sh all --allow-download --gpus 0,1 --nproc-per-node 2
```

</details>

## 3. Results

Open `outputs/understanding/summary.md` for accuracy by benchmark.
The same scores are available in `summary.csv` and `summary.json`.

[Scoring](reference.md#scoring) · [Saved results](reference.md#saved-results) · [CPU tests](reference.md#cpu-tests)

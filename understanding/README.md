# Evaluate spatial understanding

These benchmarks test how well BAGEL-SFT answers questions about images.
The full run makes 2,350 calls using greedy decoding, seed 0 and BF16.
Each GPU holds one model.

| Benchmark | Questions | Full inference calls | Maximum new tokens |
|---|---|---:|---:|
| `sat-v2` | 150 source questions, original then reversed option order | 300 | 1,024 |
| `mmsi` | MMSI-Bench Vanilla | 1,000 | 2,048 |
| `mindcube-tiny` | MindCube TinyBench raw-QA | 1,050 | 4,096 |

## Environment and model

From the repository root, [install BAGEL and download both checkpoints](../evaluation/benchmark_runner/README.md#bagel-and-bagel-sft).
Use the same environment for the benchmark loaders.

```bash
.venv/bagel/bin/python -m pip install -r understanding/requirements.txt
cp -n config.env.example config.env
export CONFIG_FILE="$PWD/config.env"
```

If your paths differ, set `EVAL_PYTHON`, `BAGEL_MODEL_PATH` and
`BAGEL_SFT_FINAL_CHECKPOINT` in `config.env`. The loader reads the tokenizer
and configs from the base directory and the understanding weights from the EMA.
For a checkpoint in a numbered training directory, it checks for `_SUCCESS`.

## Benchmark data

Run these downloads once. Save the three `export` assignments in your shell
or uncomment the corresponding paths in `config.env` for subsequent runs.

```bash
hf download array/SAT-v2 data/test-00000-of-00001.parquet --repo-type dataset \
  --revision 77d83da806d0a31f837be7b36d0dfbda230d8864 \
  --local-dir "$PWD/resources/understanding/SAT-v2"
export SAT_V2_PARQUET="$PWD/resources/understanding/SAT-v2/data/test-00000-of-00001.parquet"

hf download RunsenXu/MMSI-Bench MMSI_Bench.parquet --repo-type dataset \
  --revision ec7c92bfaf7728fcca1d61e3e224e190af309436 \
  --local-dir "$PWD/resources/understanding/MMSI-Bench"
export MMSI_PARQUET="$PWD/resources/understanding/MMSI-Bench/MMSI_Bench.parquet"

hf download MLL-Lab/MindCube data.zip --repo-type dataset \
  --revision 9c941b46a6bd65b6914669ef7a579948fc9c8467 \
  --local-dir "$PWD/resources/understanding/MindCube"
python -m zipfile -e "$PWD/resources/understanding/MindCube/data.zip" \
  "$PWD/resources/understanding/MindCube"
export MINDCUBE_DATA_ROOT="$PWD/resources/understanding/MindCube/data"
```

Set `MINDCUBE_DATA_ROOT` to the directory containing **both**
`raw/MindCube_tinybench.jsonl` and `other_all_image/`. The archive includes
a top-level `data/` directory. Extracting it into another `data/` directory
adds a second level.

For automatic SAT-v2 and MMSI downloads, leave the two parquet paths unset
and add `--allow-download` to the check and run commands. MindCube always
requires local files.

## Run and resume

Check the datasets on CPU first. This verifies the file hashes, question
counts and all 428 MindCube images without loading the model.

```bash
bash understanding/run.sh all --prepare-only
```

Run all three benchmarks in sequence, or replace `all` with `sat-v2`,
`mmsi` or `mindcube-tiny`.

```bash
CUDA_VISIBLE_DEVICES=0 bash understanding/run.sh all
```

| Option | Use |
| --- | --- |
| `--dry-run` | Print commands without reading the data or weights. |
| `--limit 5` | Try five questions per benchmark. SAT-v2 runs each twice. |
| `--nproc-per-node N` | Split questions across N GPUs without padding or repeats. |
| `--output-root DIR` | Store results in a separate directory. |

Read `outputs/understanding/summary.md` for scores, or use the JSON and CSV
copies. Short runs go to `partial/limit_N/` under the output root.

Rerun the same command to reuse completed responses from `shards/rank-*.jsonl`.
Each benchmark writes `predictions.jsonl`, `metrics.json` and a `_SUCCESS`
marker on completion. `run_manifest.json` ties results to the checkpoint,
tokenizer, data, preprocessing and decoding settings. The checkpoint check
samples bytes at the beginning, middle and end of the file. Use a new output
directory if any settings change.

Rebuild the summaries from saved answers on CPU with this command.

```bash
.venv/bagel/bin/python understanding/summarize.py --results-root outputs/understanding
```

## Scoring

The [image transform](image_transform.yaml) uses a minimum size of 378,
maximum size of 980, stride 14 and a 2,007,040-pixel limit. Decoding uses
no thinking tokens.

- [SAT-v2](https://github.com/arijitray1993/lmms-eval/tree/8856d847809d5586059fae171e8039c5af0301e1/lmms_eval/tasks/sat_real)
  averages accuracy over both option orders. The official parser uses the
  target in its fallback. The report also lists strict accuracy, parse rate
  and accuracy on questions answered correctly in both orders.
- [MMSI-Bench](https://github.com/InternRobotics/MMSI-Bench/tree/13e58a2b8b30d880d7e8a1e4a6aa1c0feda94cac)
  uses the Vanilla questions and a case-sensitive answer extractor.
- [MindCube](https://github.com/mll-lab-nu/MindCube/tree/b8b7062adf6d3e49d588a7d014a0a787553d09ec)
  uses the raw-QA prompt, response cleaning, case-sensitive parser and
  setting filter.

<details>
<summary>Dataset checksums</summary>

| File | SHA256 |
|---|---|
| SAT-v2 test parquet | `4880cf7b331d4398cd537d5faf96d26fa880ce9b6fd3c7dcdb35e253fa16091a` |
| MMSI_Bench.parquet | `72a9c94699ca88f3eba79f330ab28965ee537bccd7cbf563265982a6ff8b74b4` |
| MindCube_tinybench.jsonl | `0289eb82d81ff9aa0201ae75f86da7fd1924cf23dc202856d0579a0effd22ac8` |

</details>

## CPU verification

```bash
.venv/bagel/bin/python -m unittest discover -s understanding/tests
```

The tests cover parsing, scoring, sharding, resume and checkpoint loading
with small tensors. BAGEL code uses the [Apache-2.0 license](LICENSE).
Each benchmark retains its own terms.

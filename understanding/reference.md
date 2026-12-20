# Spatial understanding reference

Follow the [evaluation guide](README.md) to run BAGEL-SFT. Run commands from
the repository root in the `mindview` environment.

## Custom paths

Edit `config.env` if you use different paths. In a new shell, activate
`mindview` and run `export CONFIG_FILE="$PWD/config.env"` again.

| Variable | What to provide |
| --- | --- |
| `EVAL_PYTHON` | Python interpreter in the evaluation environment |
| `BAGEL_MODEL_PATH` | Base model directory with the tokenizer and model configuration |
| `BAGEL_SFT_FINAL_CHECKPOINT` | BAGEL-SFT `ema.safetensors` file |
| `SAT_V2_PARQUET` | Local SAT-v2 test file |
| `MMSI_PARQUET` | Local `MMSI_Bench.parquet` file |
| `MINDCUBE_DATA_ROOT` | Directory containing both `raw/MindCube_tinybench.jsonl` and `other_all_image/` |

The MindCube archive already contains a top-level `data/` directory.
Extract it into `resources/understanding/MindCube/` to use the default path.

Leave the two parquet paths unset to use `--allow-download`. Explicit local
paths take precedence. Add `--dry-run` to an evaluation command to inspect the
launch commands without opening data or weights.

## Scoring

Each GPU runs one BF16 model with greedy decoding, seed 0 and no thinking tokens.
The [image transform](image_transform.yaml) uses a minimum size of 378 pixels,
a maximum size of 980, a stride of 14 and a limit of 2,007,040 pixels.

### SAT-v2

The [SAT-v2 protocol](https://github.com/arijitray1993/lmms-eval/tree/8856d847809d5586059fae171e8039c5af0301e1/lmms_eval/tasks/sat_real)
scores all 300 responses across the two answer orders. The official parser
can use the correct answer letter as a fallback. The summary also reports
strict accuracy without that fallback and the percentage of questions answered
correctly in both orders. See `metrics.json` for the strict parse rate.
The response limit is 1,024 new tokens.

### MMSI-Bench

The [MMSI-Bench Vanilla protocol](https://github.com/InternRobotics/MMSI-Bench/tree/13e58a2b8b30d880d7e8a1e4a6aa1c0feda94cac)
uses exact-match accuracy. The parser looks for the first standalone uppercase
letter A–D after handling backticks. The response limit is 2,048 new tokens.

### MindCube-Tiny

The [MindCube protocol](https://github.com/mll-lab-nu/MindCube/tree/b8b7062adf6d3e49d588a7d014a0a787553d09ec)
uses the raw-QA prompt, cleans each response and applies a case-sensitive
parser. The official overall score excludes translation questions. TinyBench
contains only the among, around and rotation settings, so all 1,050 responses
count. The response limit is 4,096 new tokens.

## Saved results

Each benchmark writes `predictions.jsonl`, `metrics.json` and a `_SUCCESS` marker
on completion. Rerunning the same command reuses completed responses from
`shards/rank-*.jsonl`.

The evaluator records the checkpoint, tokenizer, data, preprocessing and decoding
settings in `run_manifest.json`. To check checkpoint identity, it samples bytes
at the beginning, middle and end of the file. A checkpoint in a numbered training
directory must have a `_SUCCESS` marker.

Use `--output-root DIR` for a separate run when you change settings. Runs with
`--limit N` write to `partial/limit_N/` under the output root.

Run this command on CPU to rebuild the full evaluation summaries from saved answers.

```bash
python understanding/summarize.py --results-root outputs/understanding
```

## Dataset checksums

The [data check](README.md#2-evaluation) (`--prepare-only`) verifies file hashes,
question counts and all 428 MindCube images without loading BAGEL.

| File | SHA256 |
| --- | --- |
| SAT-v2 test parquet | `4880cf7b331d4398cd537d5faf96d26fa880ce9b6fd3c7dcdb35e253fa16091a` |
| MMSI_Bench.parquet | `72a9c94699ca88f3eba79f330ab28965ee537bccd7cbf563265982a6ff8b74b4` |
| MindCube_tinybench.jsonl | `0289eb82d81ff9aa0201ae75f86da7fd1924cf23dc202856d0579a0effd22ac8` |

## CPU tests

```bash
python -m unittest discover -s understanding/tests
```

The tests cover parsing, scoring, sharding, resume and checkpoint loading
with small tensors. BAGEL code uses the [Apache-2.0 license](LICENSE).
Each benchmark retains its own terms.

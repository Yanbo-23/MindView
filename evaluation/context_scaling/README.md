# Context Scaling

How does the number of input views affect generation? This experiment runs
the same 1,500 cases with three input sets. For the [standard benchmark](../../README.md#2-run-evaluation),
run the six-view setting alone.

| Setting | Input views | Cases |
| --- | --- | ---: |
| C3 | Three views from the standard set | 1,500 |
| C6 | The six views used by MindView-Bench | 1,500 |
| C10 | The standard set plus four views | 1,500 |

Each smaller set is an ordered subsequence of the larger one. The scene,
instruction, anchor and target stay the same. Each setting has its own
sample IDs. The [index](../data/merged_dataset_final.jsonl) groups the three
records for each case in order, giving 4,500 predictions per model.

## Run the comparison

Follow the [benchmark setup](../../README.md#1-preparation), then run
these commands from the repository root. The same images and weights work
for both evaluations.

```bash
cp -n config.env.example config.env
export CONFIG_FILE="$PWD/config.env"
bash evaluation/run.sh --context-scaling check
bash evaluation/run.sh --context-scaling all bagel-sft-final
```

To compare the base and fine-tuned models, pass `bagel bagel-sft-final`.
To run stages separately, replace `all` with `generate`, `metrics` and
`report`, keeping `--context-scaling` on every command.

The flag selects the full index, all three view counts and the `paper` report
protocol, even if an older config selects `data/test.jsonl`. Results go to
`outputs/context_scaling/` by default. If you override output paths, use a
separate directory from standard evaluation.

## Read the results

| File under `outputs/context_scaling/reports/` | Contents |
| --- | --- |
| `scores_by_model_shot.csv` | Six scores and Avg6 for each model and setting |
| `context_deltas.csv` | Changes from C3 to C6 and from C6 to C10 |
| `table_c6_overall.csv` | The standard benchmark scores within this run |
| `scores_by_model.csv` | Mean across the three settings, weighted equally |

VGGT uses the same ten reference images to score camera geometry in every
setting. Only the input views supplied to the generator change. For each
setting, the report averages samples within tasks and gives the seven tasks
equal weight. See [metric definitions](../benchmarker_metrics/README.md#how-scores-are-computed).

![Target coverage and generation scores across input sets](../../dist/assets/context-budget.png)

In the paper, target coverage rose from 88.4% to 92.0% between C6 and C10.
The extra views did not improve generation scores for every model.

## Other view selections

For a variable number of views, use a separate `INPUT_JSON` with
`REPORT_PROTOCOL=selected` and `ALLOW_VARIABLE_CONTEXTS=1`. Start from each
C10 record, keep `shot=10` and retain all six C6 views in their original
order. Only the four additional views may be dropped. Preserve the other
record fields and set `SHOTS=10`. Run without `--context-scaling` so the
launcher uses your file. The full index supplies VGGT's reference views.

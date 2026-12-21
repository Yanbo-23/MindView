# Context scaling

How does the number of input views affect generation? Evaluate the same 1,500
cases with three sets of views, for 4,500 predictions per model.

| Setting | Input views |
| --- | --- |
| C3 | Three of the six standard views |
| C6 | All six views from [MindView-Bench](../README.md) |
| C10 | The six standard views plus four more |

Each larger set preserves the order of the smaller set. The instruction,
anchor and target stay fixed. VGGT uses the same ten reference views for scoring.

## Run the comparison

Complete the [benchmark setup](../../README.md#1-preparation), including BAGEL.
Run these commands from the repository root.

```bash
cp -n config.env.example config.env
export CONFIG_FILE="$PWD/config.env"
bash evaluation/run.sh --context-scaling check
bash evaluation/run.sh --context-scaling all bagel
```

To include BAGEL-SFT, [download the SFT weights](../benchmark_runner/README.md#bagel-and-bagel-sft) and append `bagel-sft-final` to the command.

## Read the results

Open `outputs/context_scaling/reports/bagel/` to compare the [six metrics and Overall](../benchmarker_metrics/README.md#how-scores-are-computed).
For both models, open the `bagel+bagel-sft-final/` folder instead.

| File | What it shows |
| --- | --- |
| `scores_by_model_shot.csv` | Scores for each model at C3, C6 and C10 |
| `context_deltas.csv` | Changes from C3 to C6 and from C6 to C10 |
| `table_c6_overall.csv` | Standard six-view scores |
| `scores_by_model.csv` | Mean across all three settings |

![Target coverage and generation scores across input sets](../../dist/assets/context-budget.png)

From C6 to C10, target coverage rose from 88.4% to 92.0%.
The extra views did not improve generation scores for every model.

<a name="other-view-selections"></a>
<details>
<summary>Use a custom selection of views</summary>

Start with the C10 records in the [index](../data/merged_dataset_final.jsonl).
Remove only optional views. Keep the six C6 views in order, `shot=10` and
all other fields unchanged.

In `config.env`, set `INPUT_JSON` to your new file, `SHOTS=10`,
`REPORT_PROTOCOL=selected` and `ALLOW_VARIABLE_CONTEXTS=1`.
Use a separate `OUTPUTS_ROOT` and run without `--context-scaling` so the
launcher reads your file.

</details>

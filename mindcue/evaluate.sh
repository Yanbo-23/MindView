#!/usr/bin/env bash
set -euo pipefail

# Load model and dataset paths before choosing the MindCue inputs.
output_dir="${OUTPUTS_ROOT:-$PWD/outputs/mindcue}"
set -a
source "${CONFIG_FILE:-$PWD/config.env}"
set +a
export SKIP_CONFIG=1 OUTPUTS_ROOT="$output_dir"
export INPUT_JSON="$OUTPUTS_ROOT/contexts.jsonl"
export SHOTS=10 ALLOW_VARIABLE_CONTEXTS=1 REPORT_PROTOCOL=selected

exec bash evaluation/run.sh all bagel bagel-sft-final

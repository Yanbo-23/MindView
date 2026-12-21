#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Command-line choices take precedence over paths in an existing config.env.
context_scaling=0
subset_json=""
case "${1:-}" in
  --context-scaling) context_scaling=1; shift ;;
  --subset)
    [[ -n "${2:-}" ]] || { echo "[Error] --subset requires a JSONL file." >&2; exit 2; }
    subset_json="$2"
    shift 2
    ;;
esac
source "${HERE}/env.sh"
phase="${1:-help}"
(( $# == 0 )) || shift
if [[ "${phase}" == "help" || "${phase}" == "--help" || "${phase}" == "-h" ]]; then
  cat <<'HELP'
Usage: bash evaluation/run.sh [--subset FILE | --context-scaling] PHASE [MODEL ...]

  generate  Save predictions for the selected models.
  metrics   Score predictions with CLIP, DINO, Qwen and VGGT.
  report    Check coverage and write scores_by_model.csv and related tables.
  all       Run generate, metrics and report in order.
  check     Verify the index and scripts. Validate scores if METRICS_ROOT exists.

Examples
  bash evaluation/run.sh check
  CONFIG_FILE="$PWD/config.env" bash evaluation/run.sh all bagel-sft-final

The standard benchmark has 1,500 cases. Specify a model to avoid running all eight.
Use --subset with a file from evaluation/sample_subset.py.
For --context-scaling see evaluation/context_scaling/README.md.
HELP
  exit 0
fi
case "${phase}" in all|generate|metrics|report|check) ;; *) echo "[Error] Unknown phase: ${phase}" >&2; exit 2 ;; esac
models="${MODELS:-all}"
if (( $# > 0 )); then models="$(IFS=,; echo "$*")"; fi
# Limit a full run's report to the models it actually evaluates.
if [[ "${phase}" == "all" && "${models}" == "all" ]]; then
  models="$(IFS=,; echo "${BENCHMARK_MODELS[*]}")"
fi
if [[ "${phase}" == "check" ]]; then
  evaluation_python "${PYTHON_BIN}" "${HERE}/check.py"
  for script in "${HERE}"/*.sh "${HERE}/benchmark_runner"/*.sh "${HERE}/benchmarker_metrics"/*.sh; do bash -n "${script}"; done
  if [[ ! -d "${METRICS_ROOT}" ]]; then
    echo "[check] No metrics to validate. Run the metrics stage after generation."
    exit 0
  fi
fi
if [[ "${phase}" == "all" || "${phase}" == "generate" ]]; then bash "${HERE}/run_generate.sh" "$@"; fi
if [[ "${phase}" == "all" || "${phase}" == "metrics" ]]; then bash "${HERE}/run_metrics.sh" "$@"; fi
if [[ "${phase}" == "all" || "${phase}" == "report" || "${phase}" == "check" ]]; then
  args=(--dataset-jsonl "${INPUT_JSON}" --metrics-root "${METRICS_ROOT}" --models "${models}" --protocol "${REPORT_PROTOCOL}")
  if [[ -n "${REPORT_ROOT:-}" ]]; then
    args+=(--output-dir "${REPORT_ROOT}")
  else
    args+=(--reports-root "${OUTPUTS_ROOT}/reports")
  fi
  [[ -z "${REPORT_CONFIG:-}" ]] || args+=(--config "${REPORT_CONFIG}")
  if [[ "${phase}" == "check" ]]; then args+=(--check-only); elif [[ "${REPORT_OVERWRITE:-0}" == "1" ]]; then args+=(--overwrite); fi
  evaluation_python "${PYTHON_BIN}" "${HERE}/benchmarker_metrics/build_metric_report.py" "${args[@]}"
fi

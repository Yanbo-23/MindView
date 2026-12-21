#!/usr/bin/env bash
# Load the config once so child scripts inherit the same paths after changing directories.
EVALUATION_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${EVALUATION_ROOT}/.." && pwd)"
if [[ "${SKIP_CONFIG:-0}" != "1" && -n "${CONFIG_FILE:-}" && "${EVALUATION_CONFIG_LOADED:-}" != "${CONFIG_FILE}" ]]; then
  [[ -f "${CONFIG_FILE}" ]] || { echo "[Error] CONFIG_FILE does not exist: ${CONFIG_FILE}" >&2; return 1; }
  set -a
  source "${CONFIG_FILE}"
  set +a
  export EVALUATION_CONFIG_LOADED="${CONFIG_FILE}"
fi
export PYTHON_BIN="${PYTHON_BIN:-python}"
BENCHMARK_MODELS=(bagel bagel-sft-final flux2 qwen-image-edit-2511 emu3.5 dreamomni2 sensenova-u1 sensenova-u1.5)
standard_json="${REPO_ROOT}/resources/MindView-Bench/data/test.jsonl"
full_index="${EVALUATION_ROOT}/data/merged_dataset_final.jsonl"
if [[ "${context_scaling:-0}" == 1 ]]; then
  INPUT_JSON="${full_index}"
  REPORT_PROTOCOL=paper
  SHOTS=3,6,10
elif [[ -n "${subset_json:-}" ]]; then
  INPUT_JSON="${subset_json}"
  OUTPUTS_ROOT="${OUTPUTS_ROOT:-${REPO_ROOT}/outputs/subset}"
  REPORT_PROTOCOL=selected
  SHOTS=6
fi

# Keep explicit full-index runs on the paper protocol.
if [[ -z "${REPORT_PROTOCOL:-}" && "${INPUT_JSON:-}" -ef "${full_index}" ]]; then
  REPORT_PROTOCOL=paper
fi
export REPORT_PROTOCOL="${REPORT_PROTOCOL:-selected}"
case "${REPORT_PROTOCOL}" in
  selected)
    export INPUT_JSON="${INPUT_JSON:-${standard_json}}"
    export OUTPUTS_ROOT="${OUTPUTS_ROOT:-${REPO_ROOT}/outputs/evaluation}"
    if [[ "${INPUT_JSON}" == "${standard_json}" || "${INPUT_JSON}" -ef "${standard_json}" ]]; then
      export SHOTS="${SHOTS:-6}"
    fi
    # VGGT needs the original reference views even for a single prediction.
    if [[ -z "${VGGT_COMMON_REFERENCE_GENERATION_RESULTS:-}" ]]; then
      export VGGT_CANONICAL_JSON="${VGGT_CANONICAL_JSON:-${full_index}}"
    fi
    ;;
  paper)
    export INPUT_JSON="${INPUT_JSON:-${full_index}}"
    export OUTPUTS_ROOT="${OUTPUTS_ROOT:-${REPO_ROOT}/outputs/context_scaling}"
    ;;
  *) echo "[Error] Unknown REPORT_PROTOCOL: ${REPORT_PROTOCOL}" >&2; return 1 ;;
esac
export SHOTS="${SHOTS:-3,6,10}"
export GENERATION_ROOT="${GENERATION_ROOT:-${OUTPUTS_ROOT}/generations}"
export METRICS_ROOT="${METRICS_ROOT:-${OUTPUTS_ROOT}/metrics}"
export SCANNET_ROOT="${SCANNET_ROOT:-}"
export SCANNETPP_ROOT="${SCANNETPP_ROOT:-}"
export ARKITSCENES_ROOT="${ARKITSCENES_ROOT:-}"
export DATA_SPLIT="${DATA_SPLIT:-val}"
for path_variable in INPUT_JSON OUTPUTS_ROOT GENERATION_ROOT METRICS_ROOT REPORT_ROOT \
  SCANNET_ROOT SCANNETPP_ROOT ARKITSCENES_ROOT VGGT_CANONICAL_JSON \
  BENCHMARK_OUTPUT_ROOT BAGEL_REPO_PATH VGGT_REPO_PATH EMU3P5_REPO_PATH \
  DREAMOMNI2_REPO_PATH SENSENOVA_REPO_PATH; do
  if [[ -n "${!path_variable:-}" && "${!path_variable}" != /* ]]; then
    printf -v "${path_variable}" '%s/%s' "${PWD}" "${!path_variable}"
    export "${path_variable}"
  fi
done

evaluation_python() {
  local interpreter="$1"
  shift
  command -v "${interpreter}" >/dev/null 2>&1 || {
    echo "[Error] Python interpreter not found: ${interpreter}" >&2; return 1;
  }
  "${interpreter}" "$@"
}

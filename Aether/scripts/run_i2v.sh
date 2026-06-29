#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${AETHER_PYTHON:-/NHNHOME/WORKSPACE/26moe001_D/miniconda3/envs/aether/bin/python}"
export HF_HOME="${HF_HOME:-${REPO_DIR}/.cache/huggingface}"
export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

model_snapshot() {
  local repo_cache="$1"
  local ref_file="${HF_HOME}/hub/${repo_cache}/refs/main"
  if [[ ! -f "${ref_file}" ]]; then
    local repo_id="${repo_cache#models--}"
    repo_id="$(printf "%s" "${repo_id}" | sed "s#--#/#g")"
    echo "Missing cached Hugging Face model ref: ${ref_file}" >&2
    echo "Run: HF_HOME=${HF_HOME} ${PYTHON_BIN%/python}/hf download ${repo_id}" >&2
    exit 1
  fi

  local snapshot
  snapshot="$(<"${ref_file}")"
  echo "${HF_HOME}/hub/${repo_cache}/snapshots/${snapshot}"
}

IMAGE="${1:-${REPO_DIR}/assets/example_obs/car.png}"
RAYMAP="${2:-${REPO_DIR}/assets/example_raymaps/raymap_forward_right.npy}"
OUTPUT_DIR="${3:-${REPO_DIR}/outputs/i2v}"
STEPS="${AETHER_STEPS:-50}"
SEED="${AETHER_SEED:-42}"

COGVIDEOX_MODEL="${AETHER_COGVIDEOX_MODEL:-$(model_snapshot "models--THUDM--CogVideoX-5b-I2V")}"
AETHER_MODEL="${AETHER_MODEL:-$(model_snapshot "models--AetherWorldModel--AetherV1")}"

post_recon_args=()
if [[ "${AETHER_POST_RECON:-0}" != "1" ]]; then
  post_recon_args+=(--no-post_reconstruction)
fi

"${PYTHON_BIN}" "${REPO_DIR}/scripts/demo.py" \
  --task prediction \
  --image "${IMAGE}" \
  --raymap_action "${RAYMAP}" \
  --output_dir "${OUTPUT_DIR}" \
  --num_inference_steps "${STEPS}" \
  --seed "${SEED}" \
  --cogvideox_pretrained_model_name_or_path "${COGVIDEOX_MODEL}" \
  --aether_pretrained_model_name_or_path "${AETHER_MODEL}" \
  "${post_recon_args[@]}"

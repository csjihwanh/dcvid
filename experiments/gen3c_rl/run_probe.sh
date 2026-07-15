#!/usr/bin/env bash
set -euo pipefail
DCVID=/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid
cd "$DCVID/GEN3C"; export PYTHONPATH=$(pwd)
export TORCHINDUCTOR_CACHE_DIR=$DCVID/.inductor_cache TRITON_CACHE_DIR=$DCVID/.triton_cache
export TMPDIR=$DCVID/.cache_exec HF_HOME=$DCVID/cosmos/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=3
export WANDB_DIR=$DCVID/experiments/gen3c_rl/runs
exec /NHNHOME/WORKSPACE/26moe001_D/miniconda3/envs/cosmos-predict1/bin/python \
  "$DCVID/experiments/gen3c_rl/reshoot_eval.py" "$@"

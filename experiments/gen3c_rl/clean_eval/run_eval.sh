#!/usr/bin/env bash
set -euo pipefail
DCVID=/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid
SCRATCH=/tmp/claude-3196/-NHNHOME/c463385e-dbaf-48fb-bf48-36049eb818ef/scratchpad
cd "$DCVID/GEN3C"                      # pipeline loads checkpoints/ relative to here
export PYTHONPATH=$(pwd)
export TORCHINDUCTOR_CACHE_DIR=$DCVID/.inductor_cache
export TRITON_CACHE_DIR=$DCVID/.triton_cache
export TMPDIR=$DCVID/.cache_exec       # /tmp is noexec on this box
export HF_HOME=$DCVID/cosmos/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=3          # co-locate with E4 (recon run, fewer scoring spikes)
export WANDB_MODE=disabled
PYBIN=/NHNHOME/WORKSPACE/26moe001_D/miniconda3/envs/cosmos-predict1/bin/python
exec $PYBIN "$SCRATCH/eval_clean.py" --clip celebv_TMGcgzR4le8_0.mp4 --run E1_warp_hps --ckpt lora_iter0039.pt "$@"

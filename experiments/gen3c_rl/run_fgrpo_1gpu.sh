#!/usr/bin/env bash
# Launch one Flow-GRPO experiment on a SINGLE GPU (no DDP). Reward models co-locate on the
# same GPU (cache freed before scoring). Optional supervised recon phase via --recon_frac.
# Usage: run_fgrpo_1gpu.sh <out_dir> <gpu> <with_geo> <inputs.json> [extra args...]
set -euo pipefail
DCVID=/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid
OUT_DIR=$1; GPU=$2; WITH_GEO=$3; INPUTS=$4; shift 4
NAME=$(basename "$OUT_DIR")
cd "$DCVID/GEN3C"
export PYTHONPATH=$(pwd)
export TORCHINDUCTOR_CACHE_DIR=$DCVID/.inductor_cache
export TRITON_CACHE_DIR=$DCVID/.triton_cache
export TMPDIR=$DCVID/.cache_exec
export HF_HOME=$DCVID/cosmos/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=$GPU
export WANDB_DIR=$DCVID/experiments/gen3c_rl/runs
PYBIN=/NHNHOME/WORKSPACE/26moe001_D/miniconda3/envs/cosmos-predict1/bin/python
mkdir -p "$OUT_DIR"

# single process (WORLD_SIZE unset -> no DDP). reward subprocess co-locates on the same
# physical GPU as the policy (score_group sets its CUDA_VISIBLE_DEVICES=reward_gpu).
$PYBIN "$DCVID/experiments/gen3c_rl/flowgrpo.py" \
  --inputs "$INPUTS" --out_dir "$OUT_DIR" --with_geo "$WITH_GEO" --reward_gpu "$GPU" --run_name "$NAME" \
  --vggt_root "$DCVID/experiments/gen3c_rl/runs/vggt4d" \
  --group_size 6 --iters 40 --num_steps 10 --grad_steps 4 --eta 0.3 \
  --guidance 7.0 --height 704 --width 1280 --num_frames 121 --score_frames 8 \
  --lr 1e-4 --clip 0.2 --lora_rank 8 --save_every 10 --video_every 5 "$@"

#!/usr/bin/env bash
# Launch ONE Flow-GRPO experiment DATA-PARALLEL across 4 GPUs (torchrun, 4 ranks).
# Reward models (HPS+VGGT) co-locate on each rank's own GPU (cache freed before scoring).
# Usage: run_fgrpo_4gpu.sh <out_dir> <with_geo> <inputs.json> [extra args...]
set -euo pipefail
DCVID=/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid
OUT_DIR=$1; WITH_GEO=$2; INPUTS=$3; shift 3
NAME=$(basename "$OUT_DIR")
PORT=29600

cd "$DCVID/GEN3C"
export PYTHONPATH=$(pwd)
export TORCHINDUCTOR_CACHE_DIR=$DCVID/.inductor_cache
export TRITON_CACHE_DIR=$DCVID/.triton_cache
export TMPDIR=$DCVID/.cache_exec
export HF_HOME=$DCVID/cosmos/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0,1,2,3
# Ranks intentionally skew by many minutes (independent rollout+scoring per rank before the
# end-of-iter allreduce). The PG timeout is 3h (flowgrpo.py); the NCCL heartbeat monitor must
# match, else it SIGABRTs waiting ranks after 480s (killed attempts 1/3/4 at iter 0).
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=10800
export WANDB_DIR=$DCVID/experiments/gen3c_rl/runs
PYBIN=/NHNHOME/WORKSPACE/26moe001_D/miniconda3/envs/cosmos-predict1/bin
mkdir -p "$OUT_DIR"

$PYBIN/torchrun --nnodes=1 --nproc-per-node=4 --rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:$PORT \
  "$DCVID/experiments/gen3c_rl/flowgrpo.py" \
  --inputs "$INPUTS" --out_dir "$OUT_DIR" --with_geo "$WITH_GEO" \
  --gpu_ids "0,1,2,3" --run_name "$NAME" \
  --vggt_root "$DCVID/experiments/gen3c_rl/runs/vggt4d" \
  --group_size 6 --iters 40 --num_steps 10 --grad_steps 4 --eta 0.3 \
  --guidance 7.0 --height 704 --width 1280 --num_frames 121 --score_frames 8 \
  --lr 1e-4 --clip 0.2 --lora_rank 8 --save_every 10 --video_every 5 "$@"

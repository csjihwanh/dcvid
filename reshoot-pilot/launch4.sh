#!/usr/bin/env bash
# Mixed setting only, 4 data-parallel ranks on GPUs 0-3.
set -uo pipefail
ROOT=/home/jovyan/data-1/csjihwanh/reshoot-pilot
PY=/home/jovyan/data-1/csjihwanh/.envs/wan/bin
cd "$ROOT"
CK="$ROOT/outputs/setting2_mixed_gpu23/ckpt/last.pt"
RESUME=""; [ -f "$CK" ] && RESUME="--resume $CK"
setsid env WANDB_API_KEY="${WANDB_API_KEY:-}" PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3} \
  nohup "$PY/torchrun" --nproc_per_node=${NRANKS:-4} --master_port=29601 \
    scripts/train.py --setting 2 --max-high-steps 200000 \
    --val-every 1000 --ckpt-every 500 $RESUME \
  >> outputs/setting2.log 2>&1 < /dev/null &
echo "launched setting 2 on GPUs ${GPUS:-0,1,2,3} (${NRANKS:-4} ranks) resume=${RESUME:-none}"

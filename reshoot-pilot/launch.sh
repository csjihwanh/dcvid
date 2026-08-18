#!/usr/bin/env bash
# Launch one setting, fully detached from the calling shell.
#
#   ./launch.sh 1 0,1 29561
#   ./launch.sh 2 2,3 29562
#
# setsid puts the job in its own session and process group, so a SIGTERM aimed at the
# parent shell's group -- which is what happens when the controlling session exits --
# does not reach it. Without this the run dies whenever the terminal that started it
# goes away, which is exactly how setting 2 was lost.
set -uo pipefail

SETTING="${1:?setting: 1 or 2}"
GPUS="${2:?CUDA_VISIBLE_DEVICES, e.g. 0,1}"
PORT="${3:?master port}"
STEPS="${STEPS:-200000}"

ROOT=/home/jovyan/data-1/csjihwanh/reshoot-pilot
PY=/home/jovyan/data-1/csjihwanh/.envs/wan/bin
NAME=$([ "$SETTING" = "1" ] && echo setting1_final_only_gpu01 || echo setting2_mixed_gpu23)
CKPT="$ROOT/outputs/$NAME/ckpt/last.pt"

RESUME=""
[ -f "$CKPT" ] && RESUME="--resume $CKPT"

cd "$ROOT"
setsid env \
  WANDB_API_KEY="${WANDB_API_KEY:-}" \
  PYTHONNOUSERSITE=1 \
  CUDA_VISIBLE_DEVICES="$GPUS" \
  nohup "$PY/torchrun" --nproc_per_node=2 --master_port="$PORT" \
    scripts/train.py --setting "$SETTING" --max-high-steps "$STEPS" \
    --val-every 1000 --ckpt-every 500 $RESUME \
  >> "outputs/setting${SETTING}.log" 2>&1 < /dev/null &

echo "setting $SETTING -> GPUs $GPUS, port $PORT, steps $STEPS, resume=${RESUME:-none}"

#!/bin/bash
# UCPE T2V camera-control inference on our 4 scenes x {static,turn,orbit} (demo/ours.json).
# Requires checkpoint at logs/6wodf04s/checkpoints/pytorch_model.bin (manual OneDrive download).
cd /NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid/UCPE
source scripts/set_Wan2.1-T2V-1.3B.sh
export WANDB_MODE=disabled
export WANDB_RUN_ID=6wodf04s
export PL_PREDICT__DATA="DemoDataModule"
export PL_PREDICT__MODEL__CKPT_PATH="logs/6wodf04s/checkpoints/pytorch_model.bin"

CKPT="logs/6wodf04s/checkpoints/pytorch_model.bin"
if [ ! -f "$CKPT" ]; then
  echo "ERROR: checkpoint not found at $CKPT — download it from the OneDrive link in README and place the 6wodf04s folder under logs/."
  exit 2
fi

PY=/NHNHOME/WORKSPACE/26moe001_D/miniconda3/envs/UCPE/bin/python
CUDA_VISIBLE_DEVICES=0 $PY -m src.main predict --data.input_file="demo/ours.json"
echo "UCPE INFERENCE DONE exit $?"

#!/usr/bin/env bash
# 3-arm conditioning ablation on one warmup ckpt, clips 1/3/5 (the poor fillers).
# Tests whether reshoot's hole-filling failure is caused by train/test mismatch vs recon:
#   A_g7_text    : current reshoot conditioning (CFG 7 + real T5 text)   [baseline]
#   B_g1_text    : no CFG                                                [isolates CFG]
#   C_g1_zerotext: no CFG + zero text = recon_step's exact conditioning  [isolates text too]
set -uo pipefail
RL=/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid/experiments/gen3c_rl
CK=$1; IT=$2
OUTB=$RL/runs/reshoot_ablation
mkdir -p "$OUTB"
run () { # tag guidance text
  echo "[abl] $(date +%H:%M) arm $1 (g=$2 text=$3)"
  bash "$RL/run_probe.sh" --ckpt "$CK" --iter "$IT" --clip_ids 1,3,5 --steps 30 \
    --guidance "$2" --text "$3" --tag "$1" --wandb 1 \
    --wandb_run vw_reshoot_ablation --wandb_name VW_reshoot_ablation \
    --out "$OUTB/${1}_iter${IT}" >> "$OUTB/${1}.log" 2>&1
  echo "[abl] $(date +%H:%M) arm $1 -> $(grep -oE 'mean_fill_dark=[0-9.nan]+' $OUTB/${1}.log | tail -1)"
}
run A_g7_text     7.0 prompt
run B_g1_text     1.0 prompt
run C_g1_zerotext 1.0 zero
echo "[abl] ALL DONE"

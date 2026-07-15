#!/usr/bin/env bash
# Two-stage vanilla-VDM training on 4 GPUs (DDP):
#   Stage 1  VW_vanilla_warmup : recon-ONLY (recon_frac 1.0), 150 iters. Teaches the zero-init
#            warp conditioning supervised (GT = original clip, input = round-trip holed warp).
#            Uploads recon GT/warp/x0-pred triplets to wandb every video_every iters.
#   Stage 2  VD2_vanilla_rl    : the standard RL mix (HPS+geo reward, recon_frac 0.5), 300
#            iters, resuming Stage-1's final LoRA+embedder checkpoint.
# Stage 2 launches automatically iff Stage 1 exits 0 and left a checkpoint.
set -uo pipefail
RL=/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid/experiments/gen3c_rl
RUNS=$RL/runs
CKPT=Cosmos-Predict1-7B-Video2World-vanilla
W1=$RUNS/VW_vanilla_warmup
W2=$RUNS/VD2_vanilla_rl
mkdir -p "$W1" "$W2"

echo "[2stage] === STAGE 1: recon-only warmup (1000 iters) ==="
# resume from stage-1's own latest checkpoint if one exists (restart-friendly)
RES=""
LAST1=$(ls -v "$W1"/lora_iter*.pt 2>/dev/null | tail -1)
if [ -n "$LAST1" ]; then
  N=$(basename "$LAST1" .pt | tr -dc '0-9')
  RES="--resume_lora $LAST1 --start_iter $((10#$N + 1))"
  echo "[2stage] resuming stage 1 from $LAST1 (start_iter $((10#$N + 1)))"
fi
bash "$RL/run_fgrpo_4gpu.sh" "$W1" 1 "$RUNS/inputs.json" \
  --clip_index "$RL/openvid_index.json" --video_every 5 --iters 1000 \
  --checkpoint_name "$CKPT" --recon_frac 1.0 --ckpt_every 1 \
  --frame0_dropout 0.5 --recon_sigma_mean 0.0 --embedder_lr 1e-3 \
  --save_every 25 \
  $RES --run_name VW_vanilla_warmup > "$RUNS/VW_vanilla_warmup.out" 2>&1
S1=$?
LAST=$(ls -v "$W1"/lora_iter*.pt 2>/dev/null | tail -1)
if [ "$S1" -ne 0 ] || [ -z "$LAST" ]; then
  echo "[2stage] STAGE 1 FAILED (exit=$S1, ckpt='$LAST') -- NOT starting stage 2"; exit 1
fi
echo "[2stage] stage 1 done; resuming stage 2 from $LAST"

echo "[2stage] === STAGE 2: RL (hps+geo, recon 0.5, 300 iters) ==="
bash "$RL/run_fgrpo_4gpu.sh" "$W2" 1 "$RUNS/inputs.json" \
  --clip_index "$RL/openvid_index.json" --video_every 5 --iters 300 \
  --checkpoint_name "$CKPT" --recon_frac 0.5 --ckpt_every 1 \
  --frame0_dropout 0.5 --recon_sigma_mean 0.0 \
  --resume_lora "$LAST" --run_name VD2_vanilla_rl > "$RUNS/VD2_vanilla_rl.out" 2>&1
echo "[2stage] stage 2 exit=$?"

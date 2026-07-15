#!/usr/bin/env bash
# Launch the 4-way VANILLA-VDM ablation (same GEN3C architecture + flowgrpo pipeline,
# but weights initialized from base Cosmos-Predict1-7B-Video2World instead of the GEN3C
# reshoot checkpoint; GEN3C-only warp-conditioning layers start at init).
# V1 hps | V2 hps+geo | V3 hps+recon | V4 hps+geo+recon  on GPUs 0-3.
# PRECONDITION: GPUs 0-3 are free (E1-E4 terminated).
set -euo pipefail
RL=/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid/experiments/gen3c_rl
RUNS=$RL/runs
CKPT=Cosmos-Predict1-7B-Video2World-vanilla

COMMON=(--clip_index "$RL/openvid_index.json" --video_every 5 --iters 300
        --checkpoint_name "$CKPT")

launch () { # name gpu with_geo extra...
  local NAME=$1 GPU=$2 GEO=$3; shift 3
  mkdir -p "$RUNS/$NAME"
  nohup bash "$RL/run_fgrpo_1gpu.sh" "$RUNS/$NAME" "$GPU" "$GEO" "$RUNS/inputs.json" \
    "${COMMON[@]}" --run_name "$NAME" "$@" > "$RUNS/${NAME}.out" 2>&1 &
  echo "launched $NAME on GPU $GPU (pid $!)"
}

launch V1_vanilla_hps           0 0
launch V2_vanilla_hps_geo       1 1
launch V3_vanilla_hps_recon     2 0 --recon_frac 0.5
launch V4_vanilla_hps_geo_recon 3 1 --recon_frac 0.5
echo "all 4 vanilla runs launched; logs: $RUNS/V*_*.out"

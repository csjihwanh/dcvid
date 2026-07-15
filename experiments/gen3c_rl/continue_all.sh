#!/usr/bin/env bash
# Wait for each of the 4 running experiments to finish its current 40 iters, then RESUME it
# from its final LoRA checkpoint and continue to --iters TOTAL (default 300). Does NOT touch
# the running processes. Regular reshoot video every 5 steps (recon never lands on a video iter).
set -uo pipefail
DCVID=/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid
RL=$DCVID/experiments/gen3c_rl; RUNS=$RL/runs; INPUTS=$RUNS/inputs.json; RECON=$RL/roundtrip_dataset
TOTAL=${1:-300}

continue_one() {  # out gpu with_geo name [extra...]
  local OUT=$1 GPU=$2 GEO=$3 NAME=$4; shift 4
  echo "[continue] $NAME waiting for current run to finish (history.json)..."
  while [ ! -f "$OUT/history.json" ]; do sleep 60; done
  sleep 15
  local CK="$OUT/lora_iter0039.pt"
  [ -f "$CK" ] || CK=$(ls "$OUT"/lora_iter*.pt 2>/dev/null | sort | tail -1)
  echo "[continue] $NAME resuming from $(basename "$CK") -> iter $TOTAL on GPU $GPU"
  bash "$RL/run_fgrpo_1gpu.sh" "$OUT" "$GPU" "$GEO" "$INPUTS" \
    --resume_lora "$CK" --start_iter 40 --iters "$TOTAL" --video_every 5 \
    --clip_index "$RL/openvid_index.json" \
    --run_name "${NAME}_cont" "$@" > "$RUNS/${NAME}_cont.out" 2>&1
  echo "[continue] $NAME continuation exited"
}

continue_one "$RUNS/E1_warp_hps"           0 0 E1_warp_hps &
continue_one "$RUNS/E2_warp_hps_geo"       1 1 E2_warp_hps_geo &
continue_one "$RUNS/E3_warp_hps_recon"     2 0 E3_warp_hps_recon --recon_frac 0.5 --recon_root "$RECON" &
continue_one "$RUNS/E4_warp_hps_geo_recon" 3 1 E4_warp_hps_geo_recon --recon_frac 0.5 --recon_root "$RECON" &
wait
echo "[continue] all continuations done"

#!/usr/bin/env bash
# Sample a shared input set, then launch BOTH Flow-GRPO experiments in parallel:
#   A: HPS + geometric reward   (policy GPU 0, reward GPU 1)
#   B: HPS only                 (policy GPU 2, reward GPU 3)
# Both use the SAME inputs for a fair comparison.
set -euo pipefail
DCVID=/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid
RL=$DCVID/experiments/gen3c_rl
RUNS=$RL/runs
mkdir -p "$RUNS"
PYBIN=/NHNHOME/WORKSPACE/26moe001_D/miniconda3/envs/cosmos-predict1/bin/python
N_ITEMS=${1:-16}

# 1) shared inputs (first frame + caption + assigned trajectory)
INPUTS=$RUNS/inputs.json
if [ ! -f "$INPUTS" ]; then
  $PYBIN "$RL/sample_inputs.py" --n_items "$N_ITEMS" --out_spec "$INPUTS" \
    --frames_dir "$RUNS/first_frames" --seed 0
fi

# 2) launch both, logging to files
nohup bash "$RL/run_fgrpo.sh" "$RUNS/A_hps_geo" 0 1 1 "$INPUTS" \
  > "$RUNS/A_hps_geo.out" 2>&1 &
echo "launched A (HPS+geo) pid $! -> $RUNS/A_hps_geo"
nohup bash "$RL/run_fgrpo.sh" "$RUNS/B_hps_only" 2 3 0 "$INPUTS" \
  > "$RUNS/B_hps_only.out" 2>&1 &
echo "launched B (HPS-only) pid $! -> $RUNS/B_hps_only"
echo "tail -f $RUNS/A_hps_geo.out   # to watch A"
echo "tail -f $RUNS/B_hps_only.out  # to watch B"

#!/usr/bin/env bash
# Watches VW_vanilla_warmup for new lora_iter*.pt (iter >= FROM) and runs the novel-trajectory
# reshoot probe on each, co-located on GPU3 (memory-capped). Logs montage+mean_fill_dark to the
# persistent wandb run VW_reshoot_probe (x-axis = warmup iter).
set -uo pipefail
RL=/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid/experiments/gen3c_rl
CKDIR=$RL/runs/VW_vanilla_warmup
PROBE=$RL/runs/reshoot_probe
FROM=${1:-1000}
mkdir -p "$PROBE"
declare -A seen
# seed: mark already-probed iters (montage exists) as seen
for m in "$PROBE"/iter*/montage_*.png; do
  [ -e "$m" ] || continue; it=$(basename "$(dirname "$m")" | tr -dc '0-9'); seen[$it]=1
done
echo "[daemon] watching $CKDIR for ckpts >= $FROM"
while true; do
  for ck in $(ls -v "$CKDIR"/lora_iter*.pt 2>/dev/null); do
    it=$(basename "$ck" .pt | tr -dc '0-9'); it=$((10#$it))
    [ "$it" -lt "$FROM" ] && continue
    [ -n "${seen[$it]:-}" ] && continue
    echo "[daemon] $(date +%H:%M) probing iter $it -> $ck"
    bash "$RL/run_probe.sh" --ckpt "$ck" --iter "$it" --n 10 --steps 30 --wandb 1 \
      --out "$PROBE/iter$(printf %05d $it)" >> "$PROBE/probe_$(printf %05d $it).log" 2>&1
    echo "[daemon] $(date +%H:%M) done iter $it: $(grep -oE 'mean_fill_dark=[0-9.]+' $PROBE/probe_$(printf %05d $it).log | tail -1)"
    seen[$it]=1
  done
  sleep 180
done

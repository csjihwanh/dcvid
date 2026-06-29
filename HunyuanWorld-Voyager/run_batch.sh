#!/bin/bash
# Run 8 Voyager generations (4 images x {turn_right, static}) in 2 waves of 4 (one per GPU).
cd /NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid/HunyuanWorld-Voyager
VENV=/NHNHOME/WORKSPACE/26moe001_D/miniconda3/envs/voyager
export CUDA_HOME=$VENV TOKENIZERS_PARALLELISM=false
export MODEL_BASE="$(pwd)/ckpts"

declare -A PROMPT=(
  [rocket]="A rocket launching with bright engine exhaust and billowing smoke against a clear blue sky, cinematic"
  [water]="Clear water being poured from a glass pitcher into a glass on a wooden deck, sunny green garden background, cinematic"
  [street]="A busy New York City street with pedestrians crossing, historic stone buildings, green bike lane, summer daytime, cinematic"
  [demo]="A futuristic sci-fi city with sleek spaceships and flying vehicles, towering metallic buildings, cinematic"
)

run_one () {  # $1=name  $2=type  $3=gpu
  local name=$1 type=$2 gpu=$3
  local dir="${name}_${type}"
  CUDA_VISIBLE_DEVICES=$gpu $VENV/bin/python sample_image2video.py \
    --model HYVideo-T/2 \
    --input-path "inputs/${dir}" \
    --prompt "${PROMPT[$name]}" \
    --i2v-stability --infer-steps 50 --flow-reverse --flow-shift 7.0 \
    --seed 0 --embedded-cfg-scale 6.0 \
    --save-path "results/${dir}" > "/tmp/voy_gen_${dir}.log" 2>&1
  echo "$dir exit $? -> $(ls results/${dir}/*.mp4 2>/dev/null | head -1)"
}

echo "=== WAVE 1: turn_right (motion) ==="
run_one rocket turn_right 0 &
run_one water  turn_right 1 &
run_one street turn_right 2 &
run_one demo   turn_right 3 &
wait
echo "=== WAVE 1 DONE ==="

echo "=== WAVE 2: static (no motion) ==="
run_one rocket static 0 &
run_one water  static 1 &
run_one street static 2 &
run_one demo   static 3 &
wait
echo "=== WAVE 2 DONE ==="
echo "ALL VOYAGER GENERATIONS DONE"

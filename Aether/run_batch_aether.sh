#!/bin/bash
# Aether prediction: 4 images x {forward_right (motion), static (no motion)}, 2 waves of 4 (one per GPU).
cd /NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid/Aether
AENV=/NHNHOME/WORKSPACE/26moe001_D/miniconda3/envs/aether
GEN3C=/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid/GEN3C
export CUDA_HOME=$AENV TOKENIZERS_PARALLELISM=false
RAY_MOTION=assets/example_raymaps/raymap_forward_right.npy
RAY_STATIC=assets/example_raymaps/raymap_static.npy

declare -A IMG=(
  [rocket]="$GEN3C/outputs/conditions/rocket.png"
  [water]="$GEN3C/outputs/conditions/water.png"
  [street]="$GEN3C/outputs/conditions/street.png"
  [demo]="$GEN3C/assets/diffusion/000000.png"
)

run_one () {  # $1=name $2=mtype(motion|static) $3=raymap $4=gpu
  CUDA_VISIBLE_DEVICES=$4 $AENV/bin/python scripts/demo.py --task prediction \
    --image "${IMG[$1]}" --raymap_action "$3" \
    --output_dir "outputs/${1}_${2}" > "/tmp/aether_gen_${1}_${2}.log" 2>&1
  echo "${1}_${2} exit $? -> $(ls outputs/${1}_${2}/*_rgb.mp4 2>/dev/null | head -1)"
}

echo "=== WAVE 1: motion (forward_right) ==="
run_one rocket motion "$RAY_MOTION" 0 &
run_one water  motion "$RAY_MOTION" 1 &
run_one street motion "$RAY_MOTION" 2 &
run_one demo   motion "$RAY_MOTION" 3 &
wait
echo "=== WAVE 1 DONE ==="

echo "=== WAVE 2: static (no motion) ==="
run_one rocket static "$RAY_STATIC" 0 &
run_one water  static "$RAY_STATIC" 1 &
run_one street static "$RAY_STATIC" 2 &
run_one demo   static "$RAY_STATIC" 3 &
wait
echo "=== WAVE 2 DONE ==="
echo "ALL AETHER GENERATIONS DONE"

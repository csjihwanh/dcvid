#!/bin/bash
# GEN3C: fill the missing "demo"/city scene (static + orbit) to complete the 3x4 matrix.
cd /NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid/GEN3C
PY=/NHNHOME/WORKSPACE/26moe001_D/miniconda3/envs/cosmos-predict1/bin/python
export CUDA_HOME=/NHNHOME/WORKSPACE/26moe001_D/miniconda3/envs/cosmos-predict1
export PYTHONPATH=$(pwd)
IMG=assets/diffusion/000000.png

run_one () {  # $1=save_name $2=trajectory $3=gpu
  CUDA_VISIBLE_DEVICES=$3 $PY cosmos_predict1/diffusion/inference/gen3c_single_image.py \
    --checkpoint_dir checkpoints \
    --input_image_path "$IMG" \
    --video_save_name "$1" \
    --trajectory "$2" \
    --guidance 1 \
    --foreground_masking > "/tmp/gen3c_${1}.log" 2>&1
  echo "$1 ($2) exit $? -> $(ls outputs/${1}.mp4 2>/dev/null)"
}

echo "=== GEN3C demo/city: static + orbit ==="
run_one demo_static none      0 &
run_one demo_orbit  clockwise 1 &
wait
echo "ALL GEN3C DEMO RUNS DONE"

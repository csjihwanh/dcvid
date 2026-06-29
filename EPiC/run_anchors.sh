#!/bin/bash
# Generate EPiC I2V anchor videos: 4 scenes x {static, turn_right, orbit}.
# Uses mode=image (single-image anchor) with manual captions (Qwen skipped).
cd /NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid/EPiC/inference/v2v_data
PY=/NHNHOME/WORKSPACE/26moe001_D/miniconda3/envs/epic/bin/python
OUT=../../data/test_i2v_ours
COND=/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid/GEN3C

declare -A IMG=(
  [rocket]="$COND/outputs/conditions/rocket.png"
  [water]="$COND/outputs/conditions/water.png"
  [street]="$COND/outputs/conditions/street.png"
  [demo]="$COND/assets/diffusion/000000.png"
)
declare -A CAP=(
  [rocket]="A rocket launching with bright engine exhaust and billowing smoke against a clear blue sky, cinematic"
  [water]="Clear water being poured from a glass pitcher into a glass on a wooden deck, sunny green garden background, cinematic"
  [street]="A busy New York City street with pedestrians crossing, historic stone buildings, green bike lane, summer daytime, cinematic"
  [demo]="A futuristic sci-fi city with sleek spaceships and flying vehicles, towering metallic buildings, cinematic"
)

gen () {  # $1=scene $2=cond_name $3=gpu  + camera args via $4...
  local scene=$1 cond=$2 gpu=$3; shift 3
  local save="${scene}_${cond}"
  if [ -f "$OUT/masked_videos/${save}.mp4" ]; then echo "skip $save (exists)"; return; fi
  CUDA_VISIBLE_DEVICES=$gpu $PY inference.py \
    --video_path "${IMG[$scene]}" --stride 1 --out_dir "$OUT" \
    --radius_scale 1 --mask --mode image \
    --save_name "$save" --caption "${CAP[$scene]}" "$@" \
    > "/tmp/epic_anchor_${save}.log" 2>&1
  echo "$save exit $? -> $(ls $OUT/masked_videos/${save}.mp4 2>/dev/null)"
}

# Camera condition argument sets
static_args=(--camera target --target_pose 0 0 0 0 0)
turn_args=(--camera target --target_pose 0 30 0 0 0)
orbit_args=(--camera traj --traj_txt test/trajs/loop1.txt)

for scene in rocket water street demo; do
  echo "=== scene: $scene (3 conditions in parallel on GPU 1,2,3) ==="
  gen "$scene" static     1 "${static_args[@]}" &
  gen "$scene" turn_right 2 "${turn_args[@]}" &
  gen "$scene" orbit      3 "${orbit_args[@]}" &
  wait
done
echo "ALL ANCHORS DONE"
ls "$OUT/masked_videos/"

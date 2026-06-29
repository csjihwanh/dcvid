#!/bin/bash
# Launch DynPose-100K video download via video2dataset (Panda-70M fork).
set -euo pipefail

export PATH="/NHNHOME/WORKSPACE/26moe001_D/miniconda3/envs/dynpose-dl/bin:$PATH"
DYNPOSE_100K_ROOT="/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid/dynpose-100k/dynpose_100k"
CONFIG="/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid/dynpose-100k/Panda-70M/dataset_dataloading/video2dataset/video2dataset/configs/panda70m.yaml"

mkdir -p "${DYNPOSE_100K_ROOT}/video"

exec video2dataset \
    --url_list="${DYNPOSE_100K_ROOT}/metadata.csv" \
    --output_folder="${DYNPOSE_100K_ROOT}/video" \
    --url_col="url" \
    --caption_col="caption" \
    --clip_col="timestamp" \
    --save_additional_columns="[matching_score,desirable_filtering,shot_boundary_detection]" \
    --config="${CONFIG}"

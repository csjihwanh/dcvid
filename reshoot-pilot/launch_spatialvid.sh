#!/usr/bin/env bash
# Wait for the SpatialVID QC sweep, then index, freeze validation, and train.
#
# Setting 2 (mixed mid+final) only, 4 ranks. The index and the configs are built here
# rather than checked in because the shared HIGH batch order has to be drawn from the
# index this run will actually read.
#
# WANDB_API_KEY is inherited from the caller's environment on purpose -- it is not
# written into this file, and no global wandb login is performed.
#
# NETRC is redirected into the run directory because wandb.init() persists the key to a
# netrc file on first use; left at its default it silently writes the token into
# ~/.netrc, which is exactly the global credential we were asked not to create.
#
#   GPUS=0,2,6,7 WANDB_API_KEY=... ./launch_spatialvid.sh
set -euo pipefail

ROOT=/home/jovyan/data-1/csjihwanh/reshoot-pilot
PY=/home/jovyan/data-1/csjihwanh/.envs/wan/bin
IDX=$ROOT/data_index_spatialvid
CFG=$ROOT/configs_spatialvid
GPUS=${GPUS:-0,2,6,7}
NRANKS=${NRANKS:-4}
STEPS=${STEPS:-200000}

cd "$ROOT"
mkdir -p outputs
export NETRC="$ROOT/.wandb_netrc"

# ---- 1. wait for the QC sweep to finish -------------------------------------------
while pgrep -f "[q]c_spatialvid.py" > /dev/null; do sleep 60; done
echo "[launch] QC sweep finished at $(date -Is)"

# ---- 2. index ----------------------------------------------------------------------
if [ ! -f "$IDX/high_camera_train.json" ]; then
  PYTHONNOUSERSITE=1 "$PY/python" scripts/build_index_spatialvid.py \
    --out "$IDX" --window 17 --stride 8 --workers 64 2>&1 | tee outputs/index_spatialvid.log
fi

# ---- 3. freeze the validation set and the shared HIGH order ------------------------
if [ ! -f "$CFG/fixed_validation_samples.json" ]; then
  PYTHONNOUSERSITE=1 "$PY/python" scripts/make_fixed_val.py \
    --index-dir "$IDX" --config-dir "$CFG" \
    --high-steps "$STEPS" --low-steps "$STEPS" 2>&1 | tee outputs/fixedval_spatialvid.log
fi

# ---- 4. train ----------------------------------------------------------------------
echo "[launch] training on GPUs $GPUS at $(date -Is)"
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="$GPUS" \
  "$PY/torchrun" --nproc_per_node="$NRANKS" --master_port=29611 \
  scripts/train.py --setting 2 \
    --index-dir "$IDX" --config-dir "$CFG" \
    --name setting2_spatialvid \
    --max-high-steps "$STEPS" --val-every 1000 --ckpt-every 500 \
    --wandb-project wan_vggt_spatialvid_reshoot \
    --wandb-group spatialvid_mixed_v1 \
    --world-note "4 GPUs ($GPUS), setting 2 mixed, SpatialVID-HQ" \
    ${RESUME:-} >> outputs/setting2_spatialvid.log 2>&1

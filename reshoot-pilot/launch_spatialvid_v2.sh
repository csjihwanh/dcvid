#!/usr/bin/env bash
# Restart of the SpatialVID setting-2 run, after the 2026-08-17 diagnosis of run v1.
#
# What was wrong with v1 (37,701 steps, ~40 h on 4 B200s, stopped 2026-08-17):
#
#   * It never learned. loss_final was 0.3171 over the first 4.7k steps and 0.3175 over
#     the last 4.7k; loss_mid likewise flat. val_final_traj_rot_err_deg was 6.67 at the
#     first validation and 5.95 at the last, mean 5.83 sd 1.26, slope +0.28 deg/10k steps.
#   * The weights moved anyway: 45.8% relative change in the LoRA between step 30k and
#     37k, with ||W|| growing 75.0 -> 80.2. Large motion, no objective progress: a random
#     walk at a constant lr=1e-4 on an effective batch of 4.
#   * best.pt was selected on noise. val_high defaulted to 4, so the selection metric was
#     a 4-clip mean; its 3.00 deg minimum and 8.52 deg maximum are both ~2.2 sd from the
#     mean, which is exactly what 18 draws from that spread produce.
#   * There was no step-0 baseline, so no number in the run was interpretable.
#
# What changed here, and what deliberately did NOT:
#
#   --mid-steps stays at 2.  A sweep over {2,4,8,16} plus an oracle condition (V_mid
#   replaced by the real video) on 16 held-out clips measured the anchor directly against
#   ground truth -- target_trajectory transplants the GT relative motion, so a correct
#   anchor IS a re-render of the real video. More denoising steps made it strictly worse:
#
#       steps      anchor PSNR        depth log-corr     V_mid motion
#         2        15.39 dB           0.678              0.0057
#         4        14.67  (-0.72)     0.307  (0/16 up)   0.0091
#         8        13.89  (-1.50)     0.190  (0/16 up)   0.0327
#        16        13.80  (-1.59)     0.021  (0/16 up)   0.1440
#      oracle      16.46  (+1.07)     0.799              0.0823
#
#   At 2 steps V_mid is nearly static, so VGGT recovers frame-0 geometry cleanly and
#   warping it along the target trajectory is close to the right answer -- which is the
#   reshoot task. By 16 steps V_mid has invented its own motion, *more* than the real
#   video (0.144 vs 0.0823) and unrelated to it, and VGGT reconstructs nothing usable
#   (log-corr 0.021).
#
#   CORRECTION (2026-08-18). That sweep ran on the UNTRAINED model, and --val-steps was
#   set to 2 on the strength of it. Two things were wrong with that.
#
#   First, --val-steps is not the mid-steps knob: rsp/validation.py uses it for V_mid
#   (line 100) *and* for V_final (line 129). Lowering it to 2 quartered the sampling of
#   the output video, which no measurement had ever asked for. The v2 validation videos
#   show a crosshatch lattice that v1's, at the default 8, do not.
#
#   Second, the untrained result does not survive training. Re-running the sweep from
#   ckpt/last.pt at ~1400 optimizer steps, holding the weights fixed and varying only
#   the step count over 8 held-out clips (scripts/sweep_val_steps.py):
#
#       steps   V_mid HF excess   V_final HF excess   anchor PSNR    paired t vs 2 steps
#         2         +21.0%             +31.7%           14.55         --
#         4         +19.2%             +22.4%           14.79         -2.26
#         8         +11.9%              +9.8%           14.60         -3.34
#        16          +6.2%              +3.4%           14.82         -3.66
#
#   "HF excess" is the share of 2-D spectral power above half-Nyquist, relative to the
#   ground truth's own value: a periodic splat-grid texture is exactly that, and blur
#   cannot imitate it. It falls monotonically as steps rise, at fixed weights, so the
#   lattice is a sampler artifact and not weight damage. The anchor no longer cares
#   (every paired effect |t| <= 1.11 on 8 clips) because a trained LoRA follows the
#   target camera instead of inventing its own motion -- the effect the original sweep
#   measured was a property of the untrained model only.
#
#   A LoRA-zeroed control at every step count sits within 2.5% of the ground truth
#   spectrum: the untrained model never produces the artifact because it never produces
#   the motion (its trans_err_rel is 0.679 against the trained model's 0.120). The
#   artifact needs both the trained model, to generate new content, and too few steps,
#   to render it. So --val-steps returns to 8, which is what v1 used; 16 buys another
#   6 points of spectral fidelity for double the validation time and no anchor gain.
#
#   Note the oracle is only +1.07 dB above 2-step: even a perfect V_mid barely moves the
#   anchor. The splat/warp path caps anchor PSNR near 16.5 dB regardless of its input,
#   which is a separate design question and is NOT addressed here.
#
#   --accum 8 (effective batch NRANKS*8 = 32, was 4), --fuse-objectives (one update on
#   grad(L_mid + L_final) instead of two alternating updates through one AdamW momentum
#   buffer), warmup + cosine decay, and a validation set of 32 clips that reports its own
#   standard error. Step 0 is now validated, giving the untrained baseline v1 lacked.
#
#   The section-17 shared-batch-order control is intentionally broken by --accum: the
#   setting-1/setting-2 ablation was dropped on 2026-08-17. If it is ever revived on
#   SpatialVID, run BOTH settings with this same config -- the control requires the two
#   runs to match each other, not to match v1.
#
# Config dir and run name are new so v1's frozen validation set, batch order, logs and
# checkpoints are all left intact for comparison.
#
# WANDB_API_KEY is inherited from the caller and never written into this file. The key
# used by v1 sat in ~/.netrc for two days (2026-08-13 to 15) and has still not been
# rotated -- worth doing before this run starts.
#
#   GPUS=0,1,2,3 WANDB_API_KEY=... ./launch_spatialvid_v2.sh
set -euo pipefail

ROOT=/home/jovyan/data-1/csjihwanh/reshoot-pilot
PY=/home/jovyan/data-1/csjihwanh/.envs/wan/bin
IDX=${IDX:-$ROOT/data_index_spatialvid}
CFG=${CFG:-$ROOT/configs_spatialvid_v2}

GPUS=${GPUS:-0,1,2,3}
NRANKS=${NRANKS:-4}
ACCUM=${ACCUM:-8}
OPT_STEPS=${OPT_STEPS:-3000}
MID_STEPS=${MID_STEPS:-2}
VAL_STEPS=${VAL_STEPS:-8}              # V_mid AND V_final sampling; see the correction above
LR=${LR:-1e-4}
WARMUP=${WARMUP:-200}
LR_FINAL_FRAC=${LR_FINAL_FRAC:-0.05}
VAL_HIGH=${VAL_HIGH:-32}
VAL_LOW=${VAL_LOW:-16}
VAL_VIDEOS=${VAL_VIDEOS:-4}
VAL_EVERY=${VAL_EVERY:-100}
CKPT_EVERY=${CKPT_EVERY:-100}
NAME=${NAME:-setting2_spatialvid_v2}

# one optimizer step consumes NRANKS*ACCUM windows, so the shared order must be that
# much longer than the step count -- at ACCUM=8 a 200k-entry order would run dry after
# 6250 steps.
WINDOWS=$(( OPT_STEPS * NRANKS * ACCUM ))

cd "$ROOT"
mkdir -p outputs
export NETRC="$ROOT/.wandb_netrc"

echo "[launch] $NAME: $OPT_STEPS optimizer steps, effective batch $(( NRANKS * ACCUM )), $WINDOWS windows"

# ---- freeze the validation set and the batch order (new config dir) ----------------
# VAL_IDX may list more index dirs than IDX: the training order always comes from the
# first, but the validation set can draw from several corpora so the run is scored on
# more than the distribution it was fitted to. VAL_HIGH_N/VAL_LOW_N then take one count
# per dir; a single value is split evenly.
VAL_IDX=${VAL_IDX:-$IDX}
VAL_CORPUS=${VAL_CORPUS:-}
VAL_HIGH_N=${VAL_HIGH_N:-$VAL_HIGH}
VAL_LOW_N=${VAL_LOW_N:-$VAL_LOW}
if [ ! -f "$CFG/fixed_validation_samples.json" ]; then
  PYTHONNOUSERSITE=1 "$PY/python" scripts/make_fixed_val.py \
    --index-dir $VAL_IDX ${VAL_CORPUS:+--corpus $VAL_CORPUS} --config-dir "$CFG" \
    --n-val-high $VAL_HIGH_N --n-val-low $VAL_LOW_N \
    --high-steps "$WINDOWS" --low-steps "$WINDOWS" 2>&1 | tee outputs/fixedval_${NAME}.log
fi

# ---- train -------------------------------------------------------------------------
echo "[launch] training on GPUs $GPUS at $(date -Is)"
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="$GPUS" \
  "$PY/torchrun" --nproc_per_node="$NRANKS" --master_port=29612 \
  scripts/train.py --setting 2 \
    --index-dir "$IDX" --config-dir "$CFG" \
    --name "$NAME" \
    --max-high-steps "$OPT_STEPS" \
    --accum "$ACCUM" --fuse-objectives \
    --lr "$LR" --warmup-steps "$WARMUP" --lr-final-frac "$LR_FINAL_FRAC" \
    --mid-steps "$MID_STEPS" --val-steps "$VAL_STEPS" \
    --val-high "$VAL_HIGH" --val-low "$VAL_LOW" --val-videos "$VAL_VIDEOS" \
    --val-every "$VAL_EVERY" --ckpt-every "$CKPT_EVERY" \
    --wandb-project wan_vggt_spatialvid_reshoot \
    --wandb-group spatialvid_mixed_v2 \
    --world-note "$NRANKS GPUs ($GPUS), setting 2 fused, accum $ACCUM, SpatialVID-HQ" \
    ${RESUME:-} >> outputs/${NAME}.log 2>&1

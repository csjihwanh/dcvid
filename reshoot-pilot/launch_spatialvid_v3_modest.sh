#!/usr/bin/env bash
# v3: the v2 recipe, retargeted at modest-camera-motion data and with the validation
# renderer fixed. Everything else -- optimiser, accumulation, warmup, fused objectives --
# is v2 unchanged, so this is a data + rendering change and not a training change.
#
# Why the data changed (2026-08-18):
#
#   data_index_spatialvid's high_camera split is the top 28% of windows by motion_score,
#   and motion_score is monotone in speed. Measured over all 1,154,765 windows, with
#   displacement expressed in scene depths (net_disp / depth_median):
#
#       median net_disp/depth in high_camera : 1.274
#       fraction above 1.0 scene-depth       : 59.9 %
#       fraction above 3.0 scene-depths      : 23.1 %
#
#   Above ~1.0 essentially nothing visible in frame 0 is still visible in frame 16, so
#   the anchor -- frame t's geometry splatted into a new camera -- is mostly holes, and
#   V_final has to hallucinate the rest however good the geometry is. That is what the
#   run's val_anchor_coverage ~0.55 has been reporting all along. SpatialVID's own tags
#   agree that this is dashcam material: on a 3,000-clip sample of high_camera, 95.4% is
#   tagged "forward translate", 26.0% "Street Scene" and 9.3% "Mountain Road".
#
#   The v2 validation set inherited the problem in its worst form. Its first four HIGH
#   clips -- the only ones whose videos reached W&B -- were at 6.35, 5.06, 1.07 and 0.015
#   scene-depths: two extreme drive-throughs, one moderate, and a 44-degree pan with no
#   parallax at all. Nothing in that draw is a modest-parallax reshoot.
#
#   data_index_spatialvid_modest (scripts/build_index_modest.py) re-splits the same
#   windows -- no recomputation, clip-level train/val assignment carried over verbatim --
#   on three gates:
#
#       net_disp/depth_median in [0.05, 0.6)   parallax that matters, overlap that lasts
#       net_rot_deg          >= 3              the camera turns, it does not just drive
#       pose_psnr            >= 16             annotation quality (the source used 14.0)
#
#                          windows    clips   motion  pose_psnr  baseline   rotation
#       high_camera_train  179,704   56,068   0.0306    17.54      0.237     10.9 deg
#       high_camera_val      3,640    1,125   0.0308    17.54      0.237     10.8 deg
#       low_camera_train   198,486   46,662   0.0100    18.02      0.042      3.4 deg
#
#   Median baseline falls 1.274 -> 0.237, a 5.4x reduction in how far the camera travels
#   relative to scene depth, and by construction nothing exceeds 0.6. 179,704 HIGH
#   windows is still ~1.9 epochs at 96,000 windows per 3,000-step run.
#
#   The pose_psnr gate is the part that raises the ceiling rather than just the framing.
#   An earlier measurement put the full ORACLE anchor at 16.46 dB against a 16.19 dB
#   median pose_psnr on the val windows -- the pipeline is already at the annotation
#   ceiling, so better annotations are the only way up. That gate alone drops 502,363
#   windows, which is the price.
#
#   Note the MotionTrends tag is not a usable filter: "forward translate" only falls
#   95.4% -> 88.9% under these gates, because the tag records direction and not
#   magnitude -- a slow forward walk and a highway dashcam carry the same label. The
#   numeric baseline gate is what does the work.
#
# Why VAL_STEPS is back to 8: see the correction block in launch_spatialvid_v2.sh. In
# short, --val-steps drives V_final as well as V_mid, and at 2 the output video carries
# +31.7% excess high-frequency power against ground truth (a crosshatch lattice) versus
# +9.8% at 8 -- measured on fixed weights, so it is the sampler and not the training.
#
#   GPUS=0,1,2,3 WANDB_API_KEY=... ./launch_spatialvid_v3_modest.sh
#
# WANDB_API_KEY is inherited from the caller and never written into this file.
set -euo pipefail

ROOT=/home/jovyan/data-1/csjihwanh/reshoot-pilot

export IDX=${IDX:-$ROOT/data_index_spatialvid_modest}
export CFG=${CFG:-$ROOT/configs_spatialvid_v3}
export NAME=${NAME:-setting2_modest_v3}
export VAL_STEPS=${VAL_STEPS:-8}

# Training stays on modest SpatialVID; validation spans both corpora, so the run is
# scored on a distribution it was not fitted to as well as on the one it was. DynPose
# needs no filtering to get here -- its high_camera_val already has a median
# net_disp/depth_median of 0.237, the same figure the SpatialVID gates were built to
# reach (SpatialVID's unfiltered high split sits at 1.274). Its pose_psnr is lower
# though, 15.88 against 17.54, so the two halves are reported together but are not
# interchangeable; read them with the per-corpus videos beside them.
export VAL_IDX=${VAL_IDX:-"$ROOT/data_index_spatialvid_modest $ROOT/data_index"}
export VAL_CORPUS=${VAL_CORPUS:-"spatialvid dynpose"}
export VAL_HIGH_N=${VAL_HIGH_N:-"16 16"}
export VAL_LOW_N=${VAL_LOW_N:-"8 8"}
export VAL_VIDEOS=${VAL_VIDEOS:-6}      # 3 per corpus; _video_indices splits evenly

exec "$ROOT/launch_spatialvid_v2.sh"

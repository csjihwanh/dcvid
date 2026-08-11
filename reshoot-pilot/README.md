# reshoot-pilot

End-to-end differentiable two-stage video generation / camera reshooting.

    (I_0, c) -> Wan2.2-TI2V-5B -> V_mid -> VGGT-Omega -> P_4D
             -> differentiable warp(C_GT) -> A -> Wan2.2-TI2V-5B -> V_final

One Wan backbone, invoked twice. A single shared LoRA trains in both roles; a
Role-B-only adapter injects the warped anchor. The whole HIGH-camera path is one
autograd graph, so `L_final` reaches the LoRA that produced `V_mid`.

## Verified gradient chain (spec section 14)

`reports/stage_de_gradient_verification.json`

| node | grad L2 | nonzero | finite |
| :--- | ---: | ---: | ---: |
| `dL/d z_A` (anchor latent) | 5.8e-3 | 100% | 100% |
| `dL/d A` (anchor RGB) | 8.1e-2 | ~100% | 100% |
| `dL/d uv` (projected coords) | 3.5e-4 | 34.6% | 100% |
| `dL/d world points` | 4.8e-1 | 94.1% | 100% |
| `dL/d VGGT depth` | 1.3e-2 | 94.1% | 100% |
| `dL/d VGGT pose_enc` | 1.7e0 | 94.1% | 100% |
| **`dL/d V_mid`** | **2.5e-1** | **100%** | **100%** |
| `dL/d first-Wan latent` | 7.6e-2 | 100% | 100% |
| `dL/d LoRA (shared)` | 2.9e-1 | 50%* | 100% |

Detaching the anchor collapses `dL/dV_mid` from 2.53e-1 to exactly 0, so the
gradient travels through the geometry rather than an RGB shortcut.

\* 50% is expected at init: LoRA `B` is zero, so `dL/dA = 0` until `B` moves.

## Run

    CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29531 \
        scripts/train.py --setting 1 --max-high-steps 400 --val-every 100
    CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc_per_node=2 --master_port=29532 \
        scripts/train.py --setting 2 --max-high-steps 400 --val-every 100

Stage gates, in order:

    python scripts/test_conventions.py      # camera direction, resolved empirically
    python scripts/build_index.py           # LOW/HIGH split from the score distribution
    python scripts/test_stage_bc.py         # backbone, LoRA, VAE grad, differentiable sampler
    python scripts/test_stage_de.py         # anchor + full-chain gradient (the milestone)
    python scripts/evaluate.py --ckpt ...   # section 22 diagnostics, post hoc

## Two things that silently break this experiment

**Zero-initialising the adapter's final projection.** It makes
`dL/d input = W^T grad_out` identically zero, so `dL/dz_A` is zero while `dL/dW`
looks healthy — the adapter appears to train while nothing reaches the warp, VGGT
or `V_mid`. Init at std 1e-3 instead. Any zero on that path re-breaks it.

**Applying DynamicVerse translations without scale alignment.** DynamicVerse depth
is metric; VGGT's reconstruction has arbitrary per-clip scale. On `bmx-bumps` the
ratio is 0.127, so raw metres are ~8x too large. `metric_to_vggt_scale()` matches
the median depths before the relative translation is transplanted.

## Data

DynamicVerse clips carrying `camera.npz`: DAVIS 86 + SAV 282 = 368 clips, 1820
windows. Split at quantiles of the observed motion distribution (q0.28 / q0.72),
by clip ID before windowing.

| split | windows | clips | d_trans_norm | d_rot |
| :--- | ---: | ---: | ---: | ---: |
| low_camera_train | 441 | 141 | 0.0005 | 0.110 deg/f |
| high_camera_train | 425 | 128 | 0.0195 | 2.041 deg/f |
| low_camera_val | 69 | 23 | 0.0005 | 0.091 deg/f |
| high_camera_val | 85 | 24 | 0.0222 | 2.341 deg/f |

## Peak memory

87.4 GB HIGH, 34.1 GB LOW, at 17 frames / 224x448 / 2 mid-sampler steps. 224x448
is the smallest size satisfying Wan's VAE stride 16 and VGGT's patch 14 together.

## Not yet done

- Stage G overfit (4 LOW + 4 HIGH) was skipped; the runs went F -> H.
- No `--resume` from checkpoint yet.
- `mid_steps=2` is a gradient-smoke setting, not a generation-quality setting.

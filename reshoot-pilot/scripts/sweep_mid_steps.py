#!/usr/bin/env python
"""How good is the anchor as a function of --mid-steps?

Training samples V_mid with `--mid-steps` (default 2) and validation with `--val-steps`
(default 8), so the LoRA is conditioned on one anchor distribution and scored on another.
Before picking a value we measure what the anchor is actually worth at each setting.

The decisive number is anchor PSNR against the ground-truth frames. target_trajectory()
transplants the *ground-truth* relative motion into VGGT's gauge, so a correct anchor is
a re-render of the real video: if A and gt disagree on covered pixels, the model is being
conditioned on noise no matter how much coverage it has.

The `oracle` condition replaces V_mid with the real video. It separates "V_mid is too
crude" from "the VGGT + splat pipeline is lossy regardless" -- without it a low PSNR at
every step count is unattributable.

  CUDA_VISIBLE_DEVICES=0 python scripts/sweep_mid_steps.py --n-clips 16 --shard 0 --num-shards 4
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rsp.conventions import apply_pose_scale  # noqa: E402
from rsp.datasource import load_cameras, load_depth, load_rgb  # noqa: E402
from rsp.geometry import FrozenVGGT, metric_to_vggt_scale, target_trajectory  # noqa: E402
from rsp.pipeline import ReshootPipeline  # noqa: E402
from rsp.validation import vggt_camera_motion  # noqa: E402
from rsp.warp import render_anchor, unproject_to_world  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def masked_psnr(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> float:
    """PSNR over covered pixels only.

    Splatting leaves holes wherever the new view sees geometry the source frame never
    observed. Scoring those would conflate "the anchor is wrong" with "the anchor is
    incomplete", which coverage already reports separately.
    """
    if mask.sum() < 16:
        return float("nan")
    se = ((a - b) ** 2).mean(dim=1)          # (S,H,W), mean over RGB
    mse = se[mask].mean().clamp_min(1e-12)
    return float(-10.0 * torch.log10(mse))


def log_depth_corr(d_pred: torch.Tensor, d_gt: torch.Tensor) -> float:
    """Pearson correlation of log depths.

    VGGT's reconstruction scale is arbitrary and differs per clip, so an absolute depth
    error is not comparable across clips. Correlation in log space is scale-invariant --
    it asks only whether the recovered geometry has the right *structure*.

    VGGT predicts at the RGB resolution the pipeline was fed (224x448) while load_depth
    returns the dataset's native EXR grid (e.g. 328x584), so the ground truth is resampled
    first. Nearest, not bilinear: interpolating across a depth discontinuity invents
    surfaces at intermediate depths that exist in neither frame.
    """
    p, g = d_pred.squeeze(), d_gt.squeeze()
    if p.shape[-2:] != g.shape[-2:]:
        g = torch.nn.functional.interpolate(
            g[:, None].float(), size=tuple(p.shape[-2:]), mode="nearest")[:, 0]
    p, g = p.flatten().float(), g.flatten().float()
    ok = torch.isfinite(p) & torch.isfinite(g) & (p > 1e-6) & (g > 1e-6)
    if ok.sum() < 64:
        return float("nan")
    p, g = torch.log(p[ok]), torch.log(g[ok])
    p, g = p - p.mean(), g - g.mean()
    den = (p.norm() * g.norm()).clamp_min(1e-12)
    return float((p * g).sum() / den)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-dir", type=Path, default=ROOT / "data_index_spatialvid")
    ap.add_argument("--steps-list", type=int, nargs="+", default=[2, 4, 8, 16])
    ap.add_argument("--n-clips", type=int, default=16)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--frames", type=int, default=17)
    ap.add_argument("--height", type=int, default=224)
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--sigma", type=float, default=1.1)
    ap.add_argument("--splat-radius", type=int, default=2)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--adapter-depth", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lora", type=Path, default=None,
                    help="checkpoint to load; default is an untrained LoRA (the state a "
                         "restarted run begins from)")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "mid_steps_sweep")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    dev = "cuda:0"                            # one visible device per shard

    val = json.loads((a.index_dir / "high_camera_val.json").read_text())
    # Deterministic, evenly spread subsample: the val list is written in index order, so
    # taking a contiguous prefix would sample a handful of adjacent source videos.
    stride = max(1, len(val) // a.n_clips)
    clips = [val[i * stride] for i in range(a.n_clips)]
    clips = clips[a.shard :: a.num_shards]
    print(f"[shard {a.shard}] {len(clips)} clips of {len(val)} val windows", flush=True)

    pipe = ReshootPipeline(device=dev, lora_rank=a.lora_rank, adapter_depth=a.adapter_depth)
    vggt = FrozenVGGT(device=dev)
    if a.lora:
        ck = torch.load(a.lora, map_location="cpu", weights_only=False)
        pipe.model.load_state_dict(ck["lora"], strict=False)
        pipe.adapter.load_state_dict(ck["adapter"])
        print(f"[shard {a.shard}] loaded LoRA from {a.lora} (step {ck.get('step')})", flush=True)

    rows = []
    for ci, win in enumerate(clips):
        idx = win["frames"][: a.frames]
        gt = load_rgb(win["path"], idx, size=(a.width, a.height)).to(dev)
        E_gt, _ = load_cameras(win["path"])
        E_gt = apply_pose_scale(E_gt, float(win.get("pose_scale", 1.0)))[idx].to(dev)
        ctx = pipe.encode_text([win["caption"]])
        lat_shape = pipe.latent_shape(a.frames, a.height, a.width)
        img_lat = pipe.encode_video(gt[:1].repeat(a.frames, 1, 1, 1))
        depth_dv = load_depth(win["path"], idx).to(dev)

        for cond in [str(s) for s in a.steps_list] + ["oracle"]:
            try:
                with torch.no_grad():
                    if cond == "oracle":
                        v_mid = gt                       # ceiling: perfect V_mid
                    else:
                        mid_lat = pipe.differentiable_sample(
                            img_lat, ctx, lat_shape, steps=int(cond),
                            seed=a.seed, checkpoint_steps=False)
                        v_mid = pipe.decode_latent(mid_lat).clamp(0, 1)

                    stats, pred = vggt_camera_motion(vggt, v_mid)
                    depth, extr, intr = pred["depth"], pred["extrinsics"], pred["intrinsics"]
                    world = unproject_to_world(depth, extr, intr)
                    s_scale = metric_to_vggt_scale(depth, depth_dv)
                    R_new, t_new = target_trajectory(E_gt.to(world.dtype),
                                                     extr.to(world.dtype),
                                                     trans_scale=s_scale.to(world.dtype))
                    A, alpha, _ = render_anchor(v_mid, world,
                                                R_new.to(world.dtype), t_new.to(world.dtype),
                                                intr, sigma=a.sigma, radius=a.splat_radius)
                    A = A.clamp(0, 1)
                    cov_mask = alpha > 0.5
                    row = {
                        "clip": ci, "path": str(win["path"]), "cond": cond,
                        "coverage": float(alpha.mean()),
                        "anchor_psnr": masked_psnr(A, gt, cov_mask),
                        "vmid_motion": float(stats.get("vggt_motion_score", float("nan"))),
                        "metric_scale": float(s_scale),
                    }
                    # secondary diagnostic: must not be able to discard the primary ones
                    try:
                        row["depth_logcorr"] = log_depth_corr(depth, depth_dv)
                    except Exception as e:
                        row["depth_logcorr"] = float("nan")
                        row["depth_logcorr_error"] = repr(e)
            except Exception as e:                       # one bad clip must not kill the sweep
                row = {"clip": ci, "path": str(win["path"]), "cond": cond, "error": repr(e)}
            rows.append(row)
            print(json.dumps(row), flush=True)

    (a.out / f"shard{a.shard}.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows))
    print(f"[shard {a.shard}] wrote {a.out}/shard{a.shard}.jsonl", flush=True)


if __name__ == "__main__":
    main()

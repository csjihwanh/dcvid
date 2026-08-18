#!/usr/bin/env python
"""Where does the anchor's 16.5 dB ceiling come from?

The mid-steps sweep found that feeding the REAL video as V_mid reaches only 16.46 dB
anchor PSNR -- barely 1 dB above a 2-step generated V_mid. That is the anomaly this
script decomposes.

With the real video as input, VGGT's estimated camera for frame t should already be close
to the ground-truth camera for frame t, and target_trajectory() transplants the GT
*relative* motion onto VGGT's frame-0 gauge. So the oracle warp is nearly the identity and
ought to score far above 16 dB. Something between "frame t" and "frame t re-rendered at
its own pose" is losing most of the signal.

Conditions, all on the real video, sharing one VGGT pass per clip:

  identity      splat frame t back into VGGT's OWN camera for frame t. No trajectory
                change at all, so this is pure splat round-trip loss -- the hard ceiling
                on any anchor this pipeline can produce.
  pose_s1       target trajectory with trans_scale = 1.0 (no metres->VGGT conversion)
  pose_scur     target trajectory with the shipped median-ratio estimator (the baseline)
  pose_sratmed  median of the PER-PIXEL depth ratio instead of the ratio of medians
  pose_scur_xK  the shipped scale multiplied by K in {0.25, 0.5, 2, 4}

The last group is the sensitivity test and is the point of the script: if PSNR barely
moves as the translation scale is swept over 16x, the scale estimator is not what is
costing the dB and attention belongs on the splatter. If it peaks sharply away from 1x,
the estimator is wrong and that is a cheap, large win.

No Wan model is loaded -- the oracle input is just the ground-truth frames -- so this runs
in minutes rather than paying a 15 GB checkpoint read.

  CUDA_VISIBLE_DEVICES=4 python scripts/anchor_ceiling.py --shard 0 --num-shards 4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rsp.conventions import apply_pose_scale  # noqa: E402
from rsp.datasource import load_cameras, load_depth, load_rgb  # noqa: E402
from rsp.geometry import FrozenVGGT, metric_to_vggt_scale, target_trajectory  # noqa: E402
from rsp.warp import render_anchor, unproject_to_world  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def masked_psnr(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> float:
    """PSNR over covered pixels only; holes are reported separately as coverage."""
    if mask.sum() < 16:
        return float("nan")
    se = ((a - b) ** 2).mean(dim=1)
    return float(-10.0 * torch.log10(se[mask].mean().clamp_min(1e-12)))


def per_pixel_scale(depth_vggt: torch.Tensor, depth_dv: torch.Tensor) -> float:
    """median(D_vggt / D_gt), as opposed to median(D_vggt) / median(D_gt).

    The two agree only if the depth distributions have the same shape. The shipped
    estimator takes a ratio of medians over grids of different resolutions and different
    validity masks, which is why it is worth measuring the robust alternative.
    """
    p, g = depth_vggt.squeeze(), depth_dv.squeeze()
    if p.shape[-2:] != g.shape[-2:]:
        g = torch.nn.functional.interpolate(
            g[:, None].float(), size=tuple(p.shape[-2:]), mode="nearest")[:, 0]
    p, g = p.flatten().float(), g.flatten().float()
    ok = torch.isfinite(p) & torch.isfinite(g) & (p > 1e-6) & (g > 1e-6)
    if ok.sum() < 64:
        return float("nan")
    return float((p[ok] / g[ok]).median())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-dir", type=Path, default=ROOT / "data_index_spatialvid")
    ap.add_argument("--n-clips", type=int, default=16)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--frames", type=int, default=17)
    ap.add_argument("--height", type=int, default=224)
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--sigma", type=float, default=1.1)
    ap.add_argument("--splat-radius", type=int, default=2)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "anchor_ceiling")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    dev = "cuda:0"
    val = json.loads((a.index_dir / "high_camera_val.json").read_text())
    stride = max(1, len(val) // a.n_clips)
    clips = [val[i * stride] for i in range(a.n_clips)][a.shard :: a.num_shards]
    print(f"[shard {a.shard}] {len(clips)} clips", flush=True)

    vggt = FrozenVGGT(device=dev)
    rows = []

    for ci, win in enumerate(clips):
        try:
            idx = win["frames"][: a.frames]
            gt = load_rgb(win["path"], idx, size=(a.width, a.height)).to(dev)
            E_gt, _ = load_cameras(win["path"])
            E_gt = apply_pose_scale(E_gt, float(win.get("pose_scale", 1.0)))[idx].to(dev)
            depth_dv = load_depth(win["path"], idx).to(dev)

            pred = vggt(gt)                       # one VGGT pass, shared by all conditions
            depth, extr, intr = pred["depth"], pred["extrinsics"], pred["intrinsics"]
            world = unproject_to_world(depth, extr, intr)
            s_cur = float(metric_to_vggt_scale(depth, depth_dv))
            s_rat = per_pixel_scale(depth, depth_dv)

            conds = {"identity": None, "pose_s1": 1.0, "pose_scur": s_cur,
                     "pose_sratmed": s_rat}
            for k in (0.25, 0.5, 2.0, 4.0):
                conds[f"pose_scur_x{k}"] = s_cur * k

            for name, s in conds.items():
                if name == "identity":
                    # frame t back into VGGT's own camera for frame t: no pose change
                    R_new = extr[:, :3, :3].to(world.dtype)
                    t_new = extr[:, :3, 3].to(world.dtype)
                else:
                    if s != s or s is None:       # NaN scale (e.g. no valid GT depth)
                        continue
                    R_new, t_new = target_trajectory(
                        E_gt.to(world.dtype), extr.to(world.dtype),
                        trans_scale=torch.tensor(float(s), device=dev, dtype=world.dtype))
                A, alpha, _ = render_anchor(gt, world, R_new, t_new, intr,
                                            sigma=a.sigma, radius=a.splat_radius)
                A = A.clamp(0, 1)
                row = {"clip": ci, "path": str(win["path"]), "cond": name,
                       "scale": (None if s is None else float(s)),
                       "s_cur": s_cur, "s_ratmed": s_rat,
                       "psnr": masked_psnr(A, gt, alpha > 0.5),
                       "coverage": float(alpha.mean())}
                rows.append(row)
                print(json.dumps(row), flush=True)
        except Exception as e:
            row = {"clip": ci, "path": str(win["path"]), "error": repr(e)}
            rows.append(row)
            print(json.dumps(row), flush=True)

    (a.out / f"shard{a.shard}.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows))
    print(f"[shard {a.shard}] done", flush=True)


if __name__ == "__main__":
    main()

"""Render the HIGH-camera anchors the training run actually builds, for inspection.

For each fixed-validation HIGH clip: the real clip, the anchor rendered along the target
trajectory with the per-clip pose scale applied, its coverage mask, and -- for contrast --
the same anchor with the scale omitted, which is what the validation logger was producing
before the fix.

This is the anchor as the completion stage sees it: warped from real video rather than
from V_mid, so what is on screen is the geometry and the camera, with no generative model
in the way.

    CUDA_VISIBLE_DEVICES=3 python scripts/make_anchor_demo.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rsp.conventions import apply_pose_scale  # noqa: E402
from rsp.dynamicverse import load_cameras, load_depth, load_rgb  # noqa: E402
from rsp.geometry import FrozenVGGT, metric_to_vggt_scale, target_trajectory, to_4x4  # noqa: E402
from rsp.validation import trajectory_error  # noqa: E402
from rsp.video_io import save_video  # noqa: E402
from rsp.warp import render_anchor, unproject_to_world  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixed", type=Path,
                    default=Path("/home/jovyan/data-1/csjihwanh/reshoot-pilot/configs/fixed_validation_samples.json"))
    ap.add_argument("--frames", type=int, default=17)
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--height", type=int, default=224)
    ap.add_argument("--out", type=Path,
                    default=Path("/home/jovyan/data-1/csjihwanh/reshoot-pilot/outputs/anchor_demo"))
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    size = (args.width, args.height)

    fixed = json.loads(args.fixed.read_text())
    vggt = FrozenVGGT(device="cuda")
    rows = []

    for i, w in enumerate(fixed["high"]):
        idx = w["frames"][: args.frames]
        gt = load_rgb(w["path"], idx, size=size).cuda()
        E_raw, _ = load_cameras(w["path"])
        pred = vggt(gt)
        world = unproject_to_world(pred["depth"], pred["extrinsics"], pred["intrinsics"])

        dv = load_depth(w["path"], idx).cuda()
        dv = torch.nn.functional.interpolate(dv[:, None], size=(size[1], size[0]),
                                             mode="nearest")[:, 0]
        s_m = metric_to_vggt_scale(pred["depth"], dv)

        panels, stats = {}, {}
        for tag, use_scale in (("fixed", True), ("buggy", False)):
            E = apply_pose_scale(E_raw, w["pose_scale"] if use_scale else 1.0)[idx].cuda()
            R, t = target_trajectory(E.to(world.dtype), pred["extrinsics"].to(world.dtype),
                                     trans_scale=s_m.to(world.dtype))
            A, al, _ = render_anchor(gt, world, R.to(world.dtype), t.to(world.dtype),
                                     pred["intrinsics"])
            E_t = to_4x4(torch.cat([R, t[:, :, None]], -1))
            err = trajectory_error(to_4x4(vggt(A.clamp(0, 1))["extrinsics"]).double().cpu(),
                                   E_t.double().cpu())
            panels[tag] = (A.clamp(0, 1).float(), al.float())
            stats[tag] = {"rot_err": err["traj_rot_err_deg_mean"],
                          "trans_err": err["traj_trans_err_rel"],
                          "coverage": float(al.mean())}

        A_f, al_f = panels["fixed"]
        A_b, _ = panels["buggy"]
        strip = torch.cat([gt, A_f, al_f[:, None].repeat(1, 3, 1, 1), A_b], dim=-1)
        save_video(out / f"high{i}.mp4", strip, fps=6, repeat=4)

        rows.append({"clip": w["clip_id"], "pose_scale": w["pose_scale"],
                     "motion_score": w["motion_score"], "caption": w.get("caption", "")[:230],
                     "video": f"high{i}.mp4", **{f"{k}_{kk}": vv
                                                 for k, d in stats.items()
                                                 for kk, vv in d.items()}})
        print(f"  high{i} {w['clip_id'][12:36]:<26} scale {w['pose_scale']:<6} "
              f"fixed rot {stats['fixed']['rot_err']:5.2f} cov {stats['fixed']['coverage']:.2f} | "
              f"buggy rot {stats['buggy']['rot_err']:6.2f} cov {stats['buggy']['coverage']:.2f}")

    (out / "anchor_demo.json").write_text(json.dumps(rows, indent=2))
    print(f"\n{out}")


if __name__ == "__main__":
    main()

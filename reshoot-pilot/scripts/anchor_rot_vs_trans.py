#!/usr/bin/env python
"""Is the anchor's 12 dB loss in the rotation or the translation?

anchor_ceiling.py established that splatting frame t back into VGGT's own camera scores
28.3 dB, while splatting it into the transplanted target camera scores 16.5 dB -- worse on
16/16 clips -- and that sweeping the translation scale over 16x moves that by ~1 dB. So
the translation magnitude is not where the signal goes. This splits the remaining gap.

  identity    (R_vggt, t_vggt)   no change at all
  rot_only    (R_target, t_vggt) target rotation, VGGT's own translation
  trans_only  (R_vggt, t_target) VGGT's own rotation, target translation
  full        (R_target, t_target)

Whichever of rot_only / trans_only reproduces the full loss is the component at fault.
Also reported: the geodesic angle between the target rotation and VGGT's own rotation for
the same frame. On the oracle these should nearly agree -- target_trajectory transplants
the GT *relative* motion onto VGGT's frame-0 gauge, and for the real video VGGT's relative
motion IS that motion. A large angle means the two disagree about what the camera did.

  CUDA_VISIBLE_DEVICES=4 python scripts/anchor_rot_vs_trans.py --shard 0 --num-shards 4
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


def masked_psnr(a, b, mask) -> float:
    if mask.sum() < 16:
        return float("nan")
    se = ((a - b) ** 2).mean(dim=1)
    return float(-10.0 * torch.log10(se[mask].mean().clamp_min(1e-12)))


def geodesic_deg(R1: torch.Tensor, R2: torch.Tensor) -> float:
    """Mean rotation angle between two (S,3,3) stacks, in degrees."""
    rel = torch.matmul(R1.transpose(-1, -2).double(), R2.double())
    cos = ((rel[:, 0, 0] + rel[:, 1, 1] + rel[:, 2, 2]) - 1.0) / 2.0
    return float(torch.rad2deg(torch.acos(cos.clamp(-1.0, 1.0))).mean())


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
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "anchor_rot_vs_trans")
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

            pred = vggt(gt)
            depth, extr, intr = pred["depth"], pred["extrinsics"], pred["intrinsics"]
            world = unproject_to_world(depth, extr, intr)
            s_cur = metric_to_vggt_scale(depth, depth_dv)

            R_v = extr[:, :3, :3].to(world.dtype)
            t_v = extr[:, :3, 3].to(world.dtype)
            R_t, t_t = target_trajectory(E_gt.to(world.dtype), extr.to(world.dtype),
                                         trans_scale=s_cur.to(world.dtype))

            diag = {"rot_target_vs_vggt_deg": geodesic_deg(R_v, R_t),
                    "trans_rel_diff": float((t_t - t_v).norm() / t_v.norm().clamp_min(1e-9)),
                    "scale": float(s_cur)}
            for name, (R, t) in {"identity": (R_v, t_v), "rot_only": (R_t, t_v),
                                 "trans_only": (R_v, t_t), "full": (R_t, t_t)}.items():
                A, alpha, _ = render_anchor(gt, world, R, t, intr,
                                            sigma=a.sigma, radius=a.splat_radius)
                A = A.clamp(0, 1)
                row = {"clip": ci, "path": str(win["path"]), "cond": name,
                       "psnr": masked_psnr(A, gt, alpha > 0.5),
                       "coverage": float(alpha.mean()), **diag}
                rows.append(row)
                print(json.dumps(row), flush=True)
        except Exception as e:
            rows.append({"clip": ci, "path": str(win["path"]), "error": repr(e)})
            print(json.dumps(rows[-1]), flush=True)

    (a.out / f"shard{a.shard}.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows))
    print(f"[shard {a.shard}] done", flush=True)


if __name__ == "__main__":
    main()

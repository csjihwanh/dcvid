#!/usr/bin/env python
"""Is SpatialVID's poses.npy actually world-to-camera?

anchor_rot_vs_trans.py measured, on the ORACLE (real video as V_mid, where the target
camera should reproduce the frame's own camera):

    target rotation vs VGGT's own : 0.52 deg median, against 6.99 deg of actual motion
    target translation vs VGGT's  : 1.146 relative, i.e. off by ~115% of its magnitude

and anchor_ceiling.py showed that sweeping the translation scale over 16x moves anchor
PSNR by ~1 dB, so it is not a magnitude error. Correct rotations with structurally wrong
translations is the signature of a pose-convention mismatch in the translation block only.

rsp/spatialvid.py:88 builds E as [quat_to_R(P[:,3:7]) | P[:,:3]] and documents it as
world-to-camera. If P[:,:3] is instead the camera CENTRE in world coordinates, the w2c
translation should be -R @ C, not C -- which leaves relative rotations untouched and
destroys the translations, exactly as observed.

Conditions (all oracle, one VGGT pass per clip):

    identity   splat into VGGT's own camera            -- the 28.3 dB ceiling
    current    E exactly as load_cameras returns it    -- today's 16.5 dB
    centre     t := -R @ t   (P[:,:3] read as a camera centre)
    inverted   R := R^T, t := -R^T @ t  (whole pose read as camera-to-world)

If `centre` or `inverted` jumps toward 28 dB, that is the bug and it is a one-line fix.

  CUDA_VISIBLE_DEVICES=4 python scripts/anchor_pose_convention.py --shard 0 --num-shards 4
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


def geodesic_deg(R1, R2) -> float:
    rel = torch.matmul(R1.transpose(-1, -2).double(), R2.double())
    cos = ((rel[:, 0, 0] + rel[:, 1, 1] + rel[:, 2, 2]) - 1.0) / 2.0
    return float(torch.rad2deg(torch.acos(cos.clamp(-1.0, 1.0))).mean())


def variants(E: torch.Tensor) -> dict:
    """E (T,4,4) as returned by load_cameras, reinterpreted under each convention."""
    R, t = E[:, :3, :3], E[:, :3, 3]
    out = {}
    out["current"] = E
    c = E.clone()
    c[:, :3, 3] = -torch.einsum("tij,tj->ti", R, t)
    out["centre"] = c
    v = E.clone()
    Rt = R.transpose(-1, -2)
    v[:, :3, :3] = Rt
    v[:, :3, 3] = -torch.einsum("tij,tj->ti", Rt, t)
    out["inverted"] = v
    return out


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
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "anchor_pose_convention")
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
            E_raw, _ = load_cameras(win["path"])
            depth_dv = load_depth(win["path"], idx).to(dev)

            pred = vggt(gt)
            depth, extr, intr = pred["depth"], pred["extrinsics"], pred["intrinsics"]
            world = unproject_to_world(depth, extr, intr)
            s_cur = metric_to_vggt_scale(depth, depth_dv)
            R_v = extr[:, :3, :3].to(world.dtype)
            t_v = extr[:, :3, 3].to(world.dtype)

            A, alpha, _ = render_anchor(gt, world, R_v, t_v, intr,
                                        sigma=a.sigma, radius=a.splat_radius)
            rows.append({"clip": ci, "path": str(win["path"]), "cond": "identity",
                         "psnr": masked_psnr(A.clamp(0, 1), gt, alpha > 0.5),
                         "coverage": float(alpha.mean())})
            print(json.dumps(rows[-1]), flush=True)

            for name, E in variants(E_raw).items():
                E_s = apply_pose_scale(E, float(win.get("pose_scale", 1.0)))[idx].to(dev)
                R_t, t_t = target_trajectory(E_s.to(world.dtype), extr.to(world.dtype),
                                             trans_scale=s_cur.to(world.dtype))
                A, alpha, _ = render_anchor(gt, world, R_t, t_t, intr,
                                            sigma=a.sigma, radius=a.splat_radius)
                rows.append({
                    "clip": ci, "path": str(win["path"]), "cond": name,
                    "psnr": masked_psnr(A.clamp(0, 1), gt, alpha > 0.5),
                    "coverage": float(alpha.mean()),
                    "rot_vs_vggt_deg": geodesic_deg(R_v, R_t),
                    "trans_rel_diff": float((t_t - t_v).norm() / t_v.norm().clamp_min(1e-9)),
                })
                print(json.dumps(rows[-1]), flush=True)
        except Exception as e:
            rows.append({"clip": ci, "path": str(win["path"]), "error": repr(e)})
            print(json.dumps(rows[-1]), flush=True)

    (a.out / f"shard{a.shard}.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows))
    print(f"[shard {a.shard}] done", flush=True)


if __name__ == "__main__":
    main()

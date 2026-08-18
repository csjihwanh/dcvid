"""Should C_GT come from DynamicVerse's annotation or from VGGT run on the GT clip?

Same test either way: unproject frame 0, move the camera to a later frame's pose, compare
against that frame on static, rendered pixels. What changes is where the depth and poses
come from, and the two options are not symmetric:

  dynamicverse   depth from UniDepth, poses from DynamicVerse's own solver. Two separately
                 estimated quantities that must agree on scale, which is exactly where
                 dynpose fails and where the metric subsets need no correction.

  vggt           depth and poses from ONE forward pass of the same model, so they are
                 mutually consistent by construction -- no cross-source scale to solve,
                 no per-subset convention to establish.

The second is also what the training step already runs on V_mid, so using it for C_GT
would make both sides of the reshoot come from the same estimator.

    CUDA_VISIBLE_DEVICES=0 python scripts/compare_pose_sources.py --num-clips 24
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rsp.conventions import apply_pose_scale, invert_rigid, promote_to_4x4, pose_convention_for  # noqa: E402
from rsp.dynamicverse import load_depth, load_rgb  # noqa: E402
from rsp.geometry import FrozenVGGT  # noqa: E402
from rsp.warp import soft_splat, unproject_to_world  # noqa: E402


def static_mask(path, idx, size):
    fs = sorted((Path(path) / "mask").glob("*.png"))
    if len(fs) <= max(idx):
        return None
    out = []
    for i in idx:
        m = np.array(Image.open(fs[i]).resize(size, Image.NEAREST)).astype(np.float32)
        if m.ndim == 3:
            m = m.max(-1)
        out.append(torch.from_numpy((m == 0).astype(np.float32)))
    return torch.stack(out).cuda()


def score(rgb, dep, K, E, msk):
    """Frame 0 -> every other frame; PSNR over static, rendered pixels."""
    dt = torch.float64
    H, W = rgb.shape[-2:]
    w0 = unproject_to_world(dep[:1].to(dt), E[:1, :3, :4].to(dt), K[:1].to(dt))[0].reshape(-1, 3)
    cols = rgb[0].permute(1, 2, 0).reshape(-1, 3).to(dt)
    vals, covs = [], []
    for t in range(1, rgb.shape[0]):
        img, alpha, _ = soft_splat(w0, cols, E[t, :3, :3].to(dt), E[t, :3, 3].to(dt),
                                   K[t].to(dt), H, W, sigma=1.1, radius=2)
        vis = (alpha > 0.5).float()
        if msk is not None:
            vis = vis * msk[t]
        covs.append(float(alpha.mean()))
        if float(vis.mean()) < 0.02:
            continue
        e = float(((img.float() - rgb[t]) ** 2 * vis.unsqueeze(0)).sum()
                  / (vis.sum() * 3).clamp(min=1))
        if e > 0:
            vals.append(10.0 * float(np.log10(1.0 / e)))
    return (float(np.mean(vals)) if vals else float("nan"),
            float(np.mean(covs)) if covs else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path,
                    default=Path("/home/jovyan/data-1/csjihwanh/reshoot-pilot/data_index/high_camera_train.json"))
    ap.add_argument("--num-clips", type=int, default=24)
    ap.add_argument("--frames", type=int, default=9)
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--height", type=int, default=224)
    ap.add_argument("--qc", type=Path,
                    default=Path("/home/jovyan/data-1/csjihwanh/reshoot-pilot/qc/qc.json"))
    args = ap.parse_args()
    size = (args.width, args.height)

    qc = json.loads(args.qc.read_text()) if args.qc.is_file() else {}
    wins = json.loads(args.index.read_text())
    by = {}
    for w in wins:
        by.setdefault(w["clip_id"], w)
    random.seed(0)
    sample = random.sample(list(by.values()), min(args.num_clips, len(by)))

    vggt = FrozenVGGT(device="cuda")
    rows = []
    print(f"{'clip':<28} {'DV pose':>8} {'VGGT pose':>10} {'winner':>7} {'DVcov':>6} {'VGcov':>6}")
    for w in sample:
        try:
            idx = w["frames"][: args.frames]
            rgb = load_rgb(w["path"], idx, size=size).cuda()
            msk = static_mask(w["path"], idx, size)

            # --- option A: DynamicVerse depth + DynamicVerse poses
            dep = load_depth(w["path"], idx).cuda()
            dep = torch.nn.functional.interpolate(dep[:, None], size=(size[1], size[0]),
                                                  mode="nearest")[:, 0]
            cam = np.load(Path(w["path"]) / "camera.npz")
            P = torch.from_numpy(np.asarray(cam["poses"])).double()
            nn_ = min(P.shape[0] - 1, max(idx))
            idx_p = [min(i, nn_) for i in idx]
            P = P[idx_p]
            K = torch.from_numpy(np.asarray(cam["intrinsics"])).double()
            K = K[None].expand(len(idx), 3, 3).clone() if K.dim() == 2 else K[idx_p].clone()
            with Image.open(sorted((Path(w["path"]) / "rgb").glob("*"))[0]) as im0:
                w0, h0 = im0.size
            K[:, 0] *= size[0] / w0
            K[:, 1] *= size[1] / h0
            conv = pose_convention_for(w["path"])
            E_dv = promote_to_4x4(P.cuda())
            E_dv = E_dv if conv == "w2c" else invert_rigid(E_dv)
            s = float(qc.get(w["clip_id"], {}).get("pose_scale", 1.0) or 1.0)
            E_dv = apply_pose_scale(E_dv, s)
            a, cov_a = score(rgb, dep, K.cuda(), E_dv, msk)

            # --- option B: VGGT depth + VGGT poses, one forward pass, mutually consistent
            pr = vggt(rgb)
            E_vg = promote_to_4x4(pr["extrinsics"])
            b, cov_b = score(rgb, pr["depth"], pr["intrinsics"], E_vg, msk)

            rows.append({"clip": w["clip_id"], "dv": a, "vggt": b,
                         "cov_dv": cov_a, "cov_vggt": cov_b, "scale": s})
            print(f"{w['clip_id']:<28} {a:8.2f} {b:10.2f} {'VGGT' if b > a else 'DV':>7} "
                  f"{cov_a:6.2f} {cov_b:6.2f}")
        except Exception as exc:                                    # noqa: BLE001
            print(f"{w['clip_id']:<28} skip {type(exc).__name__}")

    dv = np.array([r["dv"] for r in rows])
    vg = np.array([r["vggt"] for r in rows])
    m = np.isfinite(dv) & np.isfinite(vg)
    dv, vg = dv[m], vg[m]
    print(f"\n{'-'*70}")
    print(f"  clips compared          : {len(dv)}")
    print(f"  DynamicVerse pose+depth : median {np.median(dv):6.2f} dB")
    print(f"  VGGT pose+depth         : median {np.median(vg):6.2f} dB")
    print(f"  VGGT better on          : {(vg > dv).sum()}/{len(dv)} clips")
    print(f"  mean delta (VGGT - DV)  : {np.mean(vg - dv):+.2f} dB")
    out = Path("/home/jovyan/data-1/csjihwanh/reshoot-pilot/outputs/pose_source_compare.json")
    out.write_text(json.dumps(rows, indent=1))
    print(f"\nreport: {out}")


if __name__ == "__main__":
    main()

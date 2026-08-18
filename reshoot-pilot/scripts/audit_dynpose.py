"""Is dynpose-100k usable after solving its pose scale?

dynpose-100k was excluded from the index because its poses are COLMAP-derived (arbitrary
per-video scale) while its depth is metric, so the two cannot be composed directly. That
is a missing scalar, not corrupt data -- and the scalar is recoverable: warp frame 0 into
frame t with the translation scaled by s and pick the s that lines the static scene up.

For each clip this reports:
  * the recovered scale s and how sharply the error selects it,
  * pose consistency AT that scale, scored on static, rendered pixels only,
  * the same at s=1 (i.e. what the index build was effectively assuming).

If consistency at the recovered scale matches the metric subsets, dynpose is usable and
the fix is to store s per clip. 79,757 clips is 20x the rest of the corpus combined.

    CUDA_VISIBLE_DEVICES=4 python scripts/audit_dynpose.py --num-clips 40
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rsp.conventions import invert_rigid, promote_to_4x4  # noqa: E402
from rsp.warp import soft_splat, unproject_to_world  # noqa: E402

ROOT = Path("/home/jovyan/data/csjihwanh/dataset/dynamicverse/dynpose-100k")
CEIL = 65535.0 / 1000.0


def load_clip(cdir: Path, n_frames: int, size):
    rgb_f = sorted((cdir / "rgb").glob("*"))[:n_frames]
    dep_f = sorted((cdir / "depths").glob("*.png"))[:n_frames]
    n = min(len(rgb_f), len(dep_f))
    rgb, dep = [], []
    for i in range(n):
        im = Image.open(rgb_f[i]).convert("RGB").resize(size, Image.BICUBIC)
        rgb.append(torch.from_numpy(np.asarray(im).astype(np.float32) / 255).permute(2, 0, 1))
        d = np.array(Image.open(dep_f[i])).astype(np.float32) / 1000.0
        d = np.array(Image.fromarray(d).resize(size, Image.NEAREST))
        dep.append(torch.from_numpy(d))
    rgb = torch.stack(rgb).cuda()
    dep = torch.stack(dep).cuda()

    cam = np.load(cdir / "camera.npz")
    P = torch.from_numpy(np.asarray(cam["poses"])).double()[:n]
    K = torch.from_numpy(np.asarray(cam["intrinsics"])).double()
    K = K[None].expand(n, 3, 3).clone() if K.dim() == 2 else K[:n].clone()
    with Image.open(rgb_f[0]) as im0:
        w0, h0 = im0.size
    K[:, 0] *= size[0] / w0
    K[:, 1] *= size[1] / h0
    return rgb, dep, K.cuda(), P.cuda(), n


def static_mask(cdir: Path, n, size):
    fs = sorted((cdir / "mask").glob("*.png"))[:n]
    out = []
    for f in fs:
        m = np.array(Image.open(f).resize(size, Image.NEAREST)).astype(np.float32)
        if m.ndim == 3:
            m = m.max(-1)
        out.append(torch.from_numpy((m == 0).astype(np.float32)))
    return torch.stack(out).cuda() if out else None


def scaled_w2c(P: torch.Tensor, conv: str, s: float) -> torch.Tensor:
    """World-to-camera with the *camera centres* scaled by s.

    Scaling must act on the camera path, not on the raw w2c translation: for a w2c pair
    (R, t) the centre is C = -R^T t, so a path scaled by s has t' = -R (s C) = s t.
    Applying it in c2w first and inverting keeps that unambiguous.
    """
    E = promote_to_4x4(P)
    c2w = E if conv == "c2w" else invert_rigid(E)
    c2w = c2w.clone()
    c2w[:, :3, 3] *= s
    return invert_rigid(c2w)


def warp_score(rgb, dep, K, E, mask, sigma=1.1, radius=2):
    """Unproject frame 0, render into every frame, PSNR on static+covered pixels."""
    S, _, H, W = rgb.shape
    dt = torch.float64
    world0 = unproject_to_world(dep[:1].to(dt), E[:1, :3, :4].to(dt), K[:1].to(dt))[0].reshape(-1, 3)
    cols = rgb[0].permute(1, 2, 0).reshape(-1, 3).to(dt)
    tot, cnt = 0.0, 0
    for t in range(1, S):
        img, alpha, _ = soft_splat(world0, cols, E[t, :3, :3].to(dt), E[t, :3, 3].to(dt),
                                   K[t].to(dt), H, W, sigma=sigma, radius=radius)
        vis = (alpha > 0.5).float()
        if mask is not None:
            vis = vis * mask[t]
        if float(vis.mean()) < 0.02:
            continue
        e = ((img.float() - rgb[t]) ** 2 * vis.unsqueeze(0)).sum() / (vis.sum() * 3).clamp(min=1)
        mse = float(e)
        tot += 10.0 * float(np.log10(1.0 / max(mse, 1e-12)))
        cnt += 1
    return tot / max(cnt, 1) if cnt else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-clips", type=int, default=40)
    ap.add_argument("--frames", type=int, default=13)
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--height", type=int, default=224)
    ap.add_argument("--out", type=Path,
                    default=Path("/home/jovyan/data-1/csjihwanh/reshoot-pilot/outputs/dynpose_audit.json"))
    args = ap.parse_args()
    size = (args.width, args.height)

    names = sorted(os.listdir(ROOT))
    random.seed(0)
    random.shuffle(names)

    grid = [0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.5, 5.0, 10.0]
    rows = []
    print(f"{'clip':<40} {'conv':>5} {'best s':>8} {'PSNR@s':>8} {'PSNR@1':>8} {'gain':>7} {'clip%':>7}")
    for nm in names:
        if len(rows) >= args.num_clips:
            break
        cdir = ROOT / nm
        try:
            rgb, dep, K, P, n = load_clip(cdir, args.frames, size)
            if n < 5:
                continue
            msk = static_mask(cdir, n, size)
            best = (None, -1e9, None)
            for conv in ("c2w", "w2c"):
                for s in grid:
                    sc = warp_score(rgb, dep, K, scaled_w2c(P, conv, s), msk)
                    if np.isfinite(sc) and sc > best[1]:
                        best = (s, sc, conv)
            s_best, p_best, conv_best = best
            p_one = warp_score(rgb, dep, K, scaled_w2c(P, conv_best, 1.0), msk)
            clipped = float((dep >= CEIL - 1e-3).float().mean())
            rows.append({"clip": nm, "conv": conv_best, "scale": s_best, "psnr": p_best,
                         "psnr_at_1": p_one, "gain": p_best - p_one, "depth_clipped": clipped})
            print(f"{nm[:38]:<40} {conv_best:>5} {s_best:8.2f} {p_best:8.2f} {p_one:8.2f} "
                  f"{p_best-p_one:+7.2f} {100*clipped:6.1f}%")
        except Exception as exc:                                    # noqa: BLE001
            print(f"{nm[:38]:<40} skip {type(exc).__name__}")

    args.out.write_text(json.dumps(rows, indent=1))
    p = np.array([r["psnr"] for r in rows])
    p1 = np.array([r["psnr_at_1"] for r in rows])
    sc = np.array([r["scale"] for r in rows])
    convs = {}
    for r in rows:
        convs[r["conv"]] = convs.get(r["conv"], 0) + 1
    print(f"\n{'-'*84}")
    print(f"  clips audited                   : {len(rows)}")
    print(f"  best convention                 : {convs}")
    print(f"  recovered scale  p10/p50/p90    : {np.percentile(sc,10):.2f} / "
          f"{np.percentile(sc,50):.2f} / {np.percentile(sc,90):.2f}")
    print(f"  PSNR at recovered scale  median : {np.median(p):.2f} dB")
    print(f"  PSNR at scale=1          median : {np.median(p1):.2f} dB")
    print(f"  median gain from solving scale  : {np.median(p-p1):+.2f} dB")
    print(f"  clips >= 14 dB at best scale    : {(p>=14).sum()}/{len(p)} ({100*(p>=14).mean():.0f}%)")
    print(f"\nreport: {args.out}")


if __name__ == "__main__":
    main()

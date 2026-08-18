"""Render the pose-consistency test as watchable video, for good and bad clips alike.

For each window: unproject GT frame 0 with GT depth, then move the camera along the GT
trajectory and splat those points into every frame t. If the poses describe the real
camera motion, the result tracks the actual video. Where it does not, the poses are wrong
-- and that is what the reshoot is being trained to reproduce.

Panels are  GT | pose-predicted | absolute difference.

    CUDA_VISIBLE_DEVICES=4 python scripts/make_pose_quality_samples.py --num-scan 90
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rsp.conventions import camera_centres, invert_rigid, promote_to_4x4  # noqa: E402
from rsp.dynamicverse import load_depth, load_rgb  # noqa: E402
from rsp.video_io import save_video  # noqa: E402
from rsp.warp import soft_splat, unproject_to_world  # noqa: E402

DEPTH_CEILING_M = 65535.0 / 1000.0     # uint16 millimetres saturates here


def load_static_mask(path, idx, size):
    """1 where the pixel is STATIC background, 0 on annotated dynamic instances."""
    from PIL import Image
    fs = sorted((Path(path) / "mask").glob("*.png"))
    out = []
    for i in idx:
        m = np.array(Image.open(fs[i]).resize(size, Image.NEAREST)).astype(np.float32)
        if m.ndim == 3:
            m = m.max(-1)
        out.append(torch.from_numpy((m == 0).astype(np.float32)))
    return torch.stack(out).cuda()


def depth_panel(dep):
    """Depth as a viewable panel: inverse-depth grey, with clipped pixels flagged red.

    Clipping matters more than it looks: everything past 65.535 m lands on one shell,
    so a third of an outdoor frame can unproject into a single flat wall.
    """
    d = dep.clone()
    sat = (d >= DEPTH_CEILING_M - 1e-3)
    inv = 1.0 / d.clamp(min=0.05)
    lo = inv.amin(dim=(1, 2), keepdim=True)
    hi = inv.amax(dim=(1, 2), keepdim=True)
    g = ((inv - lo) / (hi - lo).clamp(min=1e-6)).clamp(0, 1)
    rgb = g[:, None].repeat(1, 3, 1, 1)
    rgb[:, 0][sat] = 0.85
    rgb[:, 1][sat] = 0.15
    rgb[:, 2][sat] = 0.10
    return rgb


def psnr(a, b):
    mse = float(((a.float() - b.float()) ** 2).mean())
    return float("inf") if mse <= 1e-12 else 10.0 * float(np.log10(1.0 / mse))


def psnr_masked(a, b, m):
    e = (a.float() - b.float()) ** 2
    mm = m.unsqueeze(0).expand_as(e)
    tot = mm.sum().clamp(min=1)
    mse = float((e * mm).sum() / tot)
    if float(m.mean()) < 0.02:
        return float("nan")
    return float("inf") if mse <= 1e-12 else 10.0 * float(np.log10(1.0 / mse))


def load_window(win, n_frames, size):
    idx = win["frames"][:n_frames]
    rgb = load_rgb(win["path"], idx, size=size).cuda()
    dep = load_depth(win["path"], idx).cuda()
    dep = torch.nn.functional.interpolate(dep[:, None], size=(size[1], size[0]),
                                          mode="nearest")[:, 0]
    cam = np.load(Path(win["path"]) / "camera.npz")
    P = torch.from_numpy(np.asarray(cam["poses"])).double()[idx]
    K = torch.from_numpy(np.asarray(cam["intrinsics"])).double()
    K = K[None].expand(P.shape[0], 3, 3).clone() if K.dim() == 2 else K[idx].clone()
    # intrinsics were solved at native resolution; rescale to the grid we render on
    with Image_size(win) as (w0, h0):
        K[:, 0] *= size[0] / w0
        K[:, 1] *= size[1] / h0
    E = invert_rigid(promote_to_4x4(P)).cuda()          # DynamicVerse poses are c2w
    return rgb, dep, K.cuda(), E


class Image_size:
    """Native (width, height) of a clip's first RGB frame."""

    def __init__(self, win):
        self.win = win

    def __enter__(self):
        from PIL import Image
        f = sorted((Path(self.win["path"]) / "rgb").glob("*"))[0]
        with Image.open(f) as im:
            return im.size

    def __exit__(self, *a):
        return False


def predict_from_frame0(rgb, dep, K, E, sigma=1.1, radius=2):
    """Unproject frame 0, then render it from every frame's camera."""
    S, _, H, W = rgb.shape
    # depth is float32 and the camera matrices are float64; unify before einsum
    dt = torch.float64
    world0 = unproject_to_world(dep[:1].to(dt), E[:1, :3, :4].to(dt),
                                K[:1].to(dt))[0].reshape(-1, 3)
    cols = rgb[0].permute(1, 2, 0).reshape(-1, 3).to(world0.dtype)
    out, alphas = [], []
    for t in range(S):
        img, alpha, _ = soft_splat(world0, cols, E[t, :3, :3].to(world0.dtype),
                                   E[t, :3, 3].to(world0.dtype), K[t].to(world0.dtype),
                                   H, W, sigma=sigma, radius=radius)
        out.append(img)
        alphas.append(alpha)
    return torch.stack(out).float(), torch.stack(alphas).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path,
                    default=Path("/home/jovyan/data-1/csjihwanh/reshoot-pilot/data_index/high_camera_train.json"))
    ap.add_argument("--num-scan", type=int, default=90)
    ap.add_argument("--num-show", type=int, default=4)
    ap.add_argument("--frames", type=int, default=17)
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--height", type=int, default=224)
    ap.add_argument("--out", type=Path,
                    default=Path("/home/jovyan/data-1/csjihwanh/reshoot-pilot/outputs/pose_quality"))
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    size = (args.width, args.height)

    wins = json.loads(args.index.read_text())
    random.seed(0)
    # one window per clip, so the gallery spans distinct scenes
    by_clip = {}
    for w in wins:
        by_clip.setdefault(w["clip_id"], w)
    sample = random.sample(list(by_clip.values()), min(args.num_scan, len(by_clip)))

    print(f"scanning {len(sample)} clips for pose consistency ...")
    scored = []
    for i, w in enumerate(sample):
        try:
            rgb, dep, K, E = load_window(w, args.frames, size)
            pred, alpha = predict_from_frame0(rgb, dep, K, E)
            # Score on static AND rendered pixels only. Full-frame PSNR mostly measures
            # moving subjects and disocclusion holes, neither of which the warp is meant
            # to reproduce -- it ranked visually fine clips among the worst.
            stat = load_static_mask(w["path"], w["frames"][: args.frames], size)
            vis = (alpha > 0.5).float() * stat
            per = [psnr_masked(pred[t], rgb[t], vis[t]) for t in range(rgb.shape[0])]
            C = camera_centres(E.cpu())
            path = float((C[1:] - C[:-1]).norm(dim=-1).sum())
            net = float((C[-1] - C[0]).norm())
            R0 = E[0, :3, :3].cpu()
            fwd = R0.T @ torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
            along = float((C[-1] - C[0]) @ fwd)
            # depth at the image centre says whether the scene really approached
            h, wd = dep.shape[-2:]
            cpatch = dep[:, h // 2 - 20:h // 2 + 20, wd // 2 - 20:wd // 2 + 20]
            cmed = cpatch.reshape(dep.shape[0], -1).median(dim=-1).values
            scored.append({
                "clip_id": w["clip_id"], "subset": w["subset"], "path": w["path"],
                "start": w["start"], "frames": w["frames"][: args.frames],
                "caption": w["caption"],
                "psnr_mean": float(np.nanmean(per[1:])), "psnr_last": per[-1],
                "psnr_full": float(np.mean([psnr(pred[t], rgb[t])
                                            for t in range(rgb.shape[0])][1:])),
                "static_frac": float(stat.mean()),
                "depth_clipped": float((dep >= DEPTH_CEILING_M - 1e-3).float().mean()),
                "coverage": float(alpha.mean()),
                "path_len": path, "net_disp": net, "straightness": net / max(path, 1e-9),
                "fwd_travel": along,
                "depth_first": float(cmed[0]), "depth_last": float(cmed[-1]),
            })
        except Exception as exc:                                    # noqa: BLE001
            print(f"  skip {w['clip_id']}: {type(exc).__name__}: {str(exc)[:90]}")
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(sample)}")

    scored = [r for r in scored if np.isfinite(r["psnr_mean"])]
    scored.sort(key=lambda r: r["psnr_mean"])
    worst = scored[: args.num_show]
    best = scored[-args.num_show:][::-1]

    print(f"\nscored {len(scored)} clips; rendering {len(worst)} worst + {len(best)} best")
    for tag, group in (("bad", worst), ("good", best)):
        for j, r in enumerate(group):
            w = {"path": r["path"], "frames": r["frames"], "clip_id": r["clip_id"]}
            rgb, dep, K, E = load_window(w, args.frames, size)
            pred, _ = predict_from_frame0(rgb, dep, K, E)
            diff = (pred - rgb).abs().clamp(0, 1)
            dpan = depth_panel(dep).float()
            save_video(out / f"{tag}{j}.mp4",
                       torch.cat([rgb, pred, diff, dpan], dim=-1), fps=6, repeat=4)
            r["video"] = f"{tag}{j}.mp4"
            print(f"  {tag}{j}  {r['clip_id']:<30} {r['psnr_mean']:6.2f} dB")

    payload = {"worst": worst, "best": best, "all_psnr": [r["psnr_mean"] for r in scored],
               "n_scored": len(scored)}
    (out / "pose_quality.json").write_text(json.dumps(payload, indent=2))
    p = np.array(payload["all_psnr"])
    print(f"\ndistribution: p10 {np.percentile(p,10):.2f}  p50 {np.percentile(p,50):.2f}  "
          f"p90 {np.percentile(p,90):.2f} dB")
    print(f"report: {out / 'pose_quality.json'}")


if __name__ == "__main__":
    main()

"""Quality-control sweep over every DynamicVerse clip, dynpose included.

Three rejection criteria, each measured rather than guessed:

  camera conditioning  Unproject frame 0 with the clip's own depth, move the camera to a
                       later frame's pose, and compare against that frame on STATIC,
                       actually-rendered pixels. Dynamic subjects and disocclusions are
                       excluded -- the question is geometric consistency, not scene
                       identity. Low score means the trajectory does not describe the
                       video, so training on it teaches the wrong camera motion.

  pose scale           dynpose-100k poses are COLMAP-derived and carry an arbitrary
                       per-clip scale, while its depth is metric. The missing scalar is
                       recovered here by picking the scale that maximises the consistency
                       score above. Without it dynpose looks broken (31% usable); with it
                       it matches the metric subsets (93%).

  exposure / sharpness Mean luminance and the fraction of near-black pixels catch
                       underexposed clips; Laplacian variance catches soft or defocused
                       ones. Both are computed on the real frames, not on depth.

Output is one JSON shard per worker under <out>/shards, so the sweep is resumable and
can run across several GPUs at once.

    python scripts/qc_scan.py --workers 12 --gpus 0,1,2,3,4,5
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rsp.conventions import invert_rigid, promote_to_4x4  # noqa: E402
from rsp.warp import soft_splat, unproject_to_world  # noqa: E402

ROOT = Path("/home/jovyan/data/csjihwanh/dataset/dynamicverse")
SUBSETS = ("DAVIS", "MOSE", "SAV", "VOST", "dynpose-100k", "spring", "uvo", "youtube_vis")
DEPTH_CEIL = 65535.0 / 1000.0
# dynpose is the only subset exporting world-to-camera; see rsp.conventions
W2C_SUBSETS = {"dynpose-100k"}
# only dynpose needs a scale search; the rest are already metric
SCALE_GRID = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2,
              0.5, 1.0, 2.0, 5.0, 10.0, 25.0)


def _read_rgb(p, size):
    im = Image.open(p).convert("RGB").resize(size, Image.BICUBIC)
    return torch.from_numpy(np.asarray(im).astype(np.float32) / 255.0).permute(2, 0, 1)


def _read_depth(p, size):
    d = np.array(Image.open(p)).astype(np.float32)
    d = np.array(Image.fromarray(d).resize(size, Image.NEAREST)) / 1000.0
    return torch.from_numpy(d)


def _read_mask(p, size):
    m = np.array(Image.open(p).resize(size, Image.NEAREST)).astype(np.float32)
    if m.ndim == 3:
        m = m.max(-1)
    return torch.from_numpy((m == 0).astype(np.float32))      # 1 = static


def exposure_sharpness(rgb):
    """Luminance, dark-pixel fraction and Laplacian variance on the real frames."""
    lum = (0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2])
    k = torch.tensor([[0.0, 1, 0], [1, -4, 1], [0, 1, 0]], device=rgb.device).view(1, 1, 3, 3)
    lap = torch.nn.functional.conv2d(lum.unsqueeze(1), k, padding=1)
    return {
        "luma_mean": float(lum.mean()),
        "luma_p05": float(torch.quantile(lum.flatten().float(), 0.05)),
        "dark_frac": float((lum < 0.08).float().mean()),
        "contrast": float(lum.std()),
        "sharpness": float(lap.var()),
    }


def consistency(rgb, dep, K, E, msk, targets):
    """Mean PSNR of frame-0-warped-to-frame-t over static, covered pixels."""
    dt = torch.float64
    H, W = rgb.shape[-2:]
    world0 = unproject_to_world(dep[:1].to(dt), E[:1, :3, :4].to(dt), K[:1].to(dt))[0].reshape(-1, 3)
    cols = rgb[0].permute(1, 2, 0).reshape(-1, 3).to(dt)
    vals, covs = [], []
    for t in targets:
        img, alpha, _ = soft_splat(world0, cols, E[t, :3, :3].to(dt), E[t, :3, 3].to(dt),
                                   K[t].to(dt), H, W, sigma=1.1, radius=2)
        vis = (alpha > 0.5).float()
        if msk is not None:
            vis = vis * msk[t]
        covs.append(float(alpha.mean()))
        if float(vis.mean()) < 0.02:
            continue
        e = ((img.float() - rgb[t]) ** 2 * vis.unsqueeze(0)).sum() / (vis.sum() * 3).clamp(min=1)
        vals.append(10.0 * float(np.log10(1.0 / max(float(e), 1e-12))))
    if not vals:
        return float("nan"), float(np.mean(covs)) if covs else 0.0
    return float(np.mean(vals)), float(np.mean(covs))


def scaled_w2c(P, conv, s):
    E = promote_to_4x4(P)
    c2w = E if conv == "c2w" else invert_rigid(E)
    c2w = c2w.clone()
    c2w[:, :3, 3] *= s
    return invert_rigid(c2w)


def scan_one(clip_dir: Path, subset: str, size, n_probe: int):
    rgb_f = sorted((clip_dir / "rgb").glob("*"))
    dep_f = sorted((clip_dir / "depths").glob("*.png"))
    cam = np.load(clip_dir / "camera.npz")
    poses_all = np.asarray(cam["poses"])
    # dynpose sometimes stores fewer poses than frames (solved on a subsample), so the
    # probe indices must be clamped to the SHORTEST of the three, not just rgb/depth.
    n = min(len(rgb_f), len(dep_f), poses_all.shape[0])
    if n < n_probe:
        return {"reason": "too few frames"}

    idx = [0, n // 2, n - 1][:3]
    rgb = torch.stack([_read_rgb(rgb_f[i], size) for i in idx]).cuda()
    dep = torch.stack([_read_depth(dep_f[i], size) for i in idx]).cuda()

    msk = None
    mdir = clip_dir / "mask"
    if mdir.is_dir():
        mf = sorted(mdir.glob("*.png"))
        if len(mf) >= n:
            msk = torch.stack([_read_mask(mf[i], size) for i in idx]).cuda()

    P = torch.from_numpy(poses_all).double()[idx]
    K = torch.from_numpy(np.asarray(cam["intrinsics"])).double()
    K = K[None].expand(len(idx), 3, 3).clone() if K.dim() == 2 else K[idx].clone()
    with Image.open(rgb_f[0]) as im0:
        w0, h0 = im0.size
    K[:, 0] *= size[0] / w0
    K[:, 1] *= size[1] / h0
    K, P = K.cuda(), P.cuda()

    conv = "w2c" if subset in W2C_SUBSETS else "c2w"
    targets = list(range(1, len(idx)))

    if subset in W2C_SUBSETS:
        best_s, best_p, best_cov = 1.0, -1e9, 0.0
        for s in SCALE_GRID:
            p, cov = consistency(rgb, dep, K, scaled_w2c(P, conv, s), msk, targets)
            if np.isfinite(p) and p > best_p:
                best_s, best_p, best_cov = s, p, cov
        scale, psnr, cov = best_s, best_p, best_cov
    else:
        scale = 1.0
        psnr, cov = consistency(rgb, dep, K, scaled_w2c(P, conv, 1.0), msk, targets)

    out = {"n_frames": n, "conv": conv, "pose_scale": scale,
           "pose_psnr": None if not np.isfinite(psnr) else psnr,
           "coverage": cov,
           "depth_clipped": float((dep >= DEPTH_CEIL - 1e-3).float().mean()),
           "static_frac": float(msk.mean()) if msk is not None else 1.0}
    out.update(exposure_sharpness(rgb))
    return out


def worker(rank, gpus, jobs, size, n_probe, out_dir):
    torch.cuda.set_device(int(gpus[rank % len(gpus)]))
    shard = Path(out_dir) / f"shard_{rank:03d}.json"
    done = {}
    if shard.is_file():
        try:
            done = json.loads(shard.read_text())
        except Exception:                                       # noqa: BLE001
            done = {}
    t0 = time.time()
    for i, (cdir, subset) in enumerate(jobs):
        key = f"{subset}/{Path(cdir).name}"
        if key in done:
            continue
        try:
            done[key] = {"subset": subset, "path": cdir, **scan_one(Path(cdir), subset, size, n_probe)}
        except Exception as exc:                                # noqa: BLE001
            done[key] = {"subset": subset, "path": cdir, "reason": f"{type(exc).__name__}"}
        if (i + 1) % 200 == 0:
            shard.write_text(json.dumps(done))
            if rank == 0:
                el = time.time() - t0
                print(f"  rank0 {i+1}/{len(jobs)}  {el/max(i+1,1):.2f}s/clip  "
                      f"eta {(len(jobs)-i-1)*el/max(i+1,1)/3600:.1f}h", flush=True)
    shard.write_text(json.dumps(done))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path,
                    default=Path("/home/jovyan/data-1/csjihwanh/reshoot-pilot/qc"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--gpus", default="0,1,2,3,4,5")
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--height", type=int, default=128)
    ap.add_argument("--max-per-subset", type=int, default=0)
    ap.add_argument("--only", type=Path, default=None,
                    help="JSON list of clip keys to (re)scan, ignoring shards")
    args = ap.parse_args()

    out = args.out.resolve()
    (out / "shards").mkdir(parents=True, exist_ok=True)
    size = (args.width, args.height)

    jobs = []
    for s in SUBSETS:
        sd = args.root / s
        if not sd.is_dir():
            continue
        names = sorted(os.listdir(sd))
        if args.max_per_subset:
            names = names[: args.max_per_subset]
        jobs += [(str(sd / n), s) for n in names if (sd / n / "camera.npz").is_file()]
    if args.only:
        want = set(json.loads(args.only.read_text()))
        jobs = [(c, s_) for c, s_ in jobs if f"{s_}/{Path(c).name}" in want]
    print(f"clips to scan: {len(jobs):,}")

    gpus = args.gpus.split(",")
    chunks = [jobs[i::args.workers] for i in range(args.workers)]
    mp.set_start_method("spawn", force=True)
    procs = []
    for r in range(args.workers):
        p = mp.Process(target=worker, args=(r, gpus, chunks[r], size, 3, str(out / "shards")))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()

    merged = {}
    for f in sorted((out / "shards").glob("shard_*.json")):
        merged.update(json.loads(f.read_text()))
    (out / "qc.json").write_text(json.dumps(merged))
    print(f"\nscanned {len(merged):,} clips -> {out / 'qc.json'}")


if __name__ == "__main__":
    main()

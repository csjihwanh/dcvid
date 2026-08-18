"""Quality-control sweep over SpatialVID-HQ, scored identically to DynamicVerse.

Same measurement as scripts/qc_scan.py -- unproject frame 0 with the clip's own depth,
move the camera to a later frame's pose, compare against that frame on static, covered
pixels -- so the two corpora can be compared head to head rather than by reputation.

What differs is only the loading:

  poses        (n,7) [tx,ty,tz,qx,qy,qz,qw], world-to-camera, OpenCV, metres. No
               convention guessing and no per-clip gauge to solve, unlike dynpose-100k.
  intrinsics   (n,4) normalised [fx,fy,cx,cy]; fx scales by width, fy by height.
  depth        per-clip zip of EXR frames, single channel "Z", stored as INVERSE depth
               (README section 6), so metric depth is 1/z. OpenCV in this env is built
               without the EXR codec and silently returns an all-zero array rather than
               failing, so the read goes through OpenEXR directly.
  masks        dyn_masks.npz, one scipy CSR matrix per frame (f_<i>_data/indices/indptr
               + shape), 1 = dynamic. The static mask the scorer wants is its complement;
               DynamicVerse had to have this derived.
  rgb          mp4 at 1280x720, 87 frames; indexes.txt maps annotation index -> video
               frame (stride 6).

The scale grid is swept even though the poses are documented as metric: if the depth and
the poses really are in the same units, the sweep should return 1.0 on its own, which is
a check rather than a repair.

    python scripts/qc_spatialvid.py --workers 8 --gpus 0,1,2,3 --max-clips 2000
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qc_scan import consistency, exposure_sharpness, scaled_w2c  # noqa: E402

ROOT = Path("/home/jovyan/data/csjihwanh/dataset/SpatialVID-HQ")
SCALE_GRID = (0.1, 0.2, 0.5, 0.8, 1.0, 1.25, 2.0, 5.0, 10.0)


def read_exr_depth(raw: bytes) -> np.ndarray:
    """Inverse depth from a single-channel EXR, returned as metric depth (0 = invalid)."""
    import tempfile

    import Imath
    import OpenEXR

    with tempfile.NamedTemporaryFile(suffix=".exr", delete=False) as t:
        t.write(raw)
        path = t.name
    try:
        f = OpenEXR.InputFile(path)
        hdr = f.header()
        dw = hdr["dataWindow"]
        W, H = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
        ch = list(hdr["channels"].keys())[0]
        inv = np.frombuffer(f.channel(ch, Imath.PixelType(Imath.PixelType.FLOAT)),
                            dtype=np.float32).reshape(H, W).copy()
        f.close()
    finally:
        os.unlink(path)
    depth = np.zeros_like(inv)
    ok = inv > 1e-6
    depth[ok] = 1.0 / inv[ok]
    return depth


def load_masks(npz_path: Path, idx, size):
    """Static mask (1 = static) per requested annotation frame, from CSR sparse dynamic masks."""
    from scipy.sparse import csr_matrix

    z = np.load(npz_path)
    shape = tuple(int(v) for v in z["shape"])
    out = []
    for i in idx:
        m = csr_matrix((z[f"f_{i}_data"], z[f"f_{i}_indices"], z[f"f_{i}_indptr"]),
                       shape=shape).toarray()
        t = torch.from_numpy((m > 0).astype(np.float32))[None, None]
        t = torch.nn.functional.interpolate(t, size=(size[1], size[0]), mode="nearest")
        out.append(1.0 - t[0, 0])                                  # complement -> static
    return torch.stack(out)


def read_frames(mp4: Path, want, size):
    import cv2

    cap = cv2.VideoCapture(str(mp4))
    need, got, k = set(want), {}, 0
    while len(got) < len(need):
        ok, fr = cap.read()
        if not ok:
            break
        if k in need:
            fr = cv2.resize(fr, size, interpolation=cv2.INTER_AREA)
            got[k] = torch.from_numpy(fr[:, :, ::-1].astype(np.float32) / 255.0).permute(2, 0, 1)
        k += 1
    cap.release()
    if len(got) < len(need):
        raise RuntimeError(f"decoded {len(got)}/{len(need)} frames")
    return torch.stack([got[i] for i in want])


def quat_to_w2c(P: np.ndarray) -> torch.Tensor:
    """(n,7) [t | qxyzw] -> (n,4,4) world-to-camera."""
    q = P[:, 3:7]
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ], axis=1).reshape(-1, 3, 3)
    E = np.zeros((len(P), 4, 4), dtype=np.float64)
    E[:, :3, :3] = R
    E[:, :3, 3] = P[:, :3]
    E[:, 3, 3] = 1.0
    return torch.from_numpy(E)


def scan_one(ann: Path, depth_zip: Path, video: Path, size):
    lines = (ann / "indexes.txt").read_text().split()
    nums = [int(v) for v in lines if v.lstrip("-").isdigit()]
    # "# total 15 indexes 0 0 1 6 2 12 ..." -> count, then (annotation index, video frame) pairs
    vid_idx = nums[1:][1::2]

    P = np.load(ann / "poses.npy")
    Kn = np.load(ann / "intrinsics.npy")
    n = min(len(P), len(Kn), len(vid_idx))
    if n < 3:
        return {"reason": "too few frames"}
    idx = [0, n // 2, n - 1]

    with zipfile.ZipFile(depth_zip) as z:
        names = sorted(m for m in z.namelist() if m.endswith(".exr"))
        if len(names) < n:
            return {"reason": "depth frames missing"}
        dep_np = [read_exr_depth(z.read(names[i])) for i in idx]
    dep = torch.stack([
        torch.nn.functional.interpolate(torch.from_numpy(d)[None, None],
                                        size=(size[1], size[0]), mode="nearest")[0, 0]
        for d in dep_np]).cuda()

    rgb = read_frames(video, [vid_idx[i] for i in idx], size).cuda()

    msk = None
    if (ann / "dyn_masks.npz").is_file():
        try:
            msk = load_masks(ann / "dyn_masks.npz", idx, size).cuda()
        except Exception:                                          # noqa: BLE001
            msk = None

    K = torch.zeros(len(idx), 3, 3, dtype=torch.float64)
    kk = torch.from_numpy(Kn[idx].astype(np.float64))
    K[:, 0, 0] = kk[:, 0] * size[0]
    K[:, 1, 1] = kk[:, 1] * size[1]
    K[:, 0, 2] = kk[:, 2] * size[0]
    K[:, 1, 2] = kk[:, 3] * size[1]
    K[:, 2, 2] = 1.0
    K = K.cuda()
    E_all = quat_to_w2c(P)[idx].cuda()

    targets = list(range(1, len(idx)))
    best_s, best_p, best_cov = 1.0, -1e9, 0.0
    for s in SCALE_GRID:
        p, cov = consistency(rgb, dep, K, scaled_w2c(E_all, "w2c", s), msk, targets)
        if np.isfinite(p) and p > best_p:
            best_s, best_p, best_cov = s, p, cov
    p1, cov1 = consistency(rgb, dep, K, scaled_w2c(E_all, "w2c", 1.0), msk, targets)

    C = -torch.einsum("nij,nj->ni", E_all[:, :3, :3].transpose(1, 2), E_all[:, :3, 3])
    move = float(torch.norm(C[1:] - C[:-1], dim=-1).sum())

    out = {"n_frames": n, "conv": "w2c",
           "pose_scale": best_s,
           "pose_psnr": None if not np.isfinite(best_p) else best_p,
           "pose_psnr_s1": None if not np.isfinite(p1) else p1,
           "coverage": cov1 if np.isfinite(p1) else best_cov,
           "move_dist_m": move,
           "depth_med": float(dep[dep > 0].median()) if (dep > 0).any() else 0.0,
           "depth_invalid": float((dep <= 0).float().mean()),
           "static_frac": float(msk.mean()) if msk is not None else 1.0}
    out.update(exposure_sharpness(rgb))
    return out


def worker(rank, gpus, jobs, size, out_dir):
    torch.cuda.set_device(int(gpus[rank % len(gpus)]))
    shard = Path(out_dir) / f"shard_{rank:03d}.json"
    done = {}
    if shard.is_file():
        try:
            done = json.loads(shard.read_text())
        except Exception:                                          # noqa: BLE001
            done = {}
    t0 = time.time()
    for i, (key, ann, dz, vid) in enumerate(jobs):
        if key in done:
            continue
        try:
            done[key] = {"clip": key, **scan_one(Path(ann), Path(dz), Path(vid), size)}
        except Exception as exc:                                   # noqa: BLE001
            done[key] = {"clip": key, "reason": f"{type(exc).__name__}: {str(exc)[:60]}"}
        if (i + 1) % 50 == 0:
            shard.write_text(json.dumps(done))
            if rank == 0:
                el = time.time() - t0
                print(f"  rank0 {i+1}/{len(jobs)}  {el/max(i+1,1):.2f}s/clip  "
                      f"eta {(len(jobs)-i-1)*el/max(i+1,1)/60:.1f}min", flush=True)
    shard.write_text(json.dumps(done))


def build_jobs(root: Path, max_clips: int):
    """Clips having depth + annotations + video, via one listing per group.

    Per-clip is_dir()/is_file() probes are ~300k stat calls on this GPFS mount and take
    longer than the scan itself; three directory listings per group answer the same
    question in seconds.
    """
    jobs = []
    for g in sorted((root / "depths").iterdir()):
        if not g.is_dir():
            continue
        ann_g, vid_g = root / "annotations" / g.name, root / "videos" / g.name
        if not ann_g.is_dir() or not vid_g.is_dir():
            continue
        have_ann = {e.name for e in os.scandir(ann_g)}
        have_vid = {e.name[:-4] for e in os.scandir(vid_g) if e.name.endswith(".mp4")}
        for e in sorted(os.scandir(g), key=lambda x: x.name):
            if not e.name.endswith(".zip"):
                continue
            cid = e.name[:-4]
            if cid in have_ann and cid in have_vid:
                jobs.append((f"{g.name}/{cid}", str(ann_g / cid), e.path,
                             str(vid_g / f"{cid}.mp4")))
    if max_clips and len(jobs) > max_clips:
        step = len(jobs) / max_clips                               # spread across groups
        jobs = [jobs[int(i * step)] for i in range(max_clips)]
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path,
                    default=Path("/home/jovyan/data-1/csjihwanh/reshoot-pilot/qc_spatialvid"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--height", type=int, default=128)
    ap.add_argument("--max-clips", type=int, default=2000)
    args = ap.parse_args()

    out = args.out.resolve()
    (out / "shards").mkdir(parents=True, exist_ok=True)
    size = (args.width, args.height)

    jobs = build_jobs(args.root, args.max_clips)
    print(f"clips to scan: {len(jobs):,}")

    gpus = args.gpus.split(",")
    chunks = [jobs[i::args.workers] for i in range(args.workers)]
    mp.set_start_method("spawn", force=True)
    procs = []
    for r in range(args.workers):
        p = mp.Process(target=worker, args=(r, gpus, chunks[r], size, str(out / "shards")))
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

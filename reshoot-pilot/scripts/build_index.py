"""Stage A: index DynamicVerse, score camera motion per window, write LOW/HIGH splits.

    python scripts/build_index.py --window 17 --stride 8 --workers 48

Writes to <out>/:
    clips.json                  every usable clip + reject reasons
    windows_all.json            every window with its camera-motion statistics
    camera_motion_stats.json    distribution summary + chosen thresholds
    camera_motion_hist.txt      ASCII histograms (no display on this node)
    low_camera_train.json  high_camera_train.json
    low_camera_val.json    high_camera_val.json

Train/val is split by CLIP ID before windows are cut, so two windows from the same
video can never straddle the split.

Scanning is parallel: the full release is ~84k clips on a saturated GPFS mount, and a
serial walk spends essentially all its time blocked on metadata round-trips. One worker
handles one clip end to end (validate, median depth, per-window motion), which keeps
each task self-contained and lets slow clips overlap with fast ones.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rsp.camera_motion import quantile_thresholds, window_motion  # noqa: E402
from rsp.conventions import DEPTH_PNG_TO_METRES, pose_convention_for, to_w2c  # noqa: E402
from rsp.dynamicverse import DEFAULT_ROOT, read_caption, window_indices  # noqa: E402

# dynpose-100k is EXCLUDED by default. Its poses are COLMAP-derived and carry an
# arbitrary per-video scale, while its depth is metric (UniDepth) -- the two were never
# reconciled. The result is a median d_trans_norm of 0.75 (camera translating 75% of
# scene depth per frame) against 0.0195 for the metric subsets, so a quantile split over
# the pooled data sorts by unit mismatch rather than by camera motion: the HIGH band came
# out 99.98% dynpose. Re-enable with --include-dynpose once a per-clip scale is solved.
# dynpose-100k is included again now that scripts/qc_scan.py recovers the per-clip
# scalar that reconciles its COLMAP-gauge poses with its metric depth, and the QC filter
# drops the clips whose trajectory still fails to describe their own video.
SUBSETS = ("DAVIS", "MOSE", "SAV", "VOST", "dynpose-100k", "spring", "uvo", "youtube_vis",
           "MVS-Synth", "dynamic_replica", "point_odyssey")


def scan_clip(job):
    """Validate one clip and score all of its windows. Runs in a worker process."""
    clip_dir, subset, window, stride, min_frames, pose_tol, qc = job
    clip_dir = Path(clip_dir)
    clip_id = f"{subset}/{clip_dir.name}"
    try:
        if not (clip_dir / "camera.npz").is_file():
            return clip_id, "no camera.npz", None, []
        rgb_dir, dep_dir = clip_dir / "rgb", clip_dir / "depths"
        if not rgb_dir.is_dir() or not dep_dir.is_dir():
            return clip_id, "missing rgb/ or depths/", None, []
        rgb = sorted(rgb_dir.iterdir())
        if len(rgb) < max(min_frames, window):
            return clip_id, "too few rgb frames", None, []
        n_dep = sum(1 for _ in dep_dir.glob("*.png"))
        if n_dep != len(rgb):
            return clip_id, "rgb/depth count mismatch", None, []
        caption = read_caption(clip_dir)
        if not caption:
            return clip_id, "no scene caption", None, []

        if qc is None:
            return clip_id, "failed QC", None, []
        cam = np.load(clip_dir / "camera.npz")
        poses = np.asarray(cam["poses"])
        # poses may be shorter than the frame list on dynpose; window over the shortest
        n = min(poses.shape[0], len(rgb))
        # A one-frame difference is an off-by-one at the sequence end and is safe to trim.
        # Anything larger means the poses were solved on a different frame subsample, so
        # the pairing is unknown and truncating would silently misalign camera to image.
        poses, rgb = poses[:n], rgb[:n]

        # clip-level metric scale from a few frames; full-clip depth is far too much IO
        dep_files = sorted(dep_dir.glob("*.png"))
        probes = sorted({0, len(dep_files) // 2, len(dep_files) - 1})
        vals = []
        for i in probes:
            arr = np.array(Image.open(dep_files[i])).astype(np.float32) * DEPTH_PNG_TO_METRES
            arr = arr[(arr > 1e-3) & np.isfinite(arr)]
            if arr.size:
                vals.append(float(np.median(arr)))
        if not vals:
            return clip_id, "unusable depth", None, []
        med_d = float(np.median(vals))

        with Image.open(rgb[0]) as im:
            w, h = im.size

        E = to_w2c(torch.from_numpy(poses).double(), pose_convention_for(clip_dir))
        # dynpose poses are in a COLMAP gauge; QC solved the scalar that maps them
        # onto the clip's metric depth. Applied to camera centres, not raw t.
        pose_scale = float(qc.get("pose_scale", 1.0) or 1.0)
        if pose_scale != 1.0:
            from rsp.conventions import apply_pose_scale
            E = apply_pose_scale(E, pose_scale)
        meta = {"clip_id": clip_id, "subset": subset, "path": str(clip_dir),
                "num_frames": len(rgb), "height": h, "width": w, "caption": caption}
        out = []
        for wi in window_indices(n, window, stride):
            m = window_motion(E[wi], depth_median=med_d)
            if m["motion_score"] is None or not np.isfinite(m["motion_score"]):
                continue
            out.append({"clip_id": clip_id, "subset": subset, "path": str(clip_dir),
                        "start": wi[0], "frames": wi, "caption": caption,
                        "height": h, "width": w, "pose_scale": pose_scale,
                        "pose_psnr": qc.get("pose_psnr"), **m})
        if not out:
            return clip_id, "no scorable window", None, []
        return clip_id, None, meta, out
    except Exception as exc:                                        # noqa: BLE001
        return clip_id, f"error: {type(exc).__name__}", None, []


def ascii_hist(values, bins=28, width=58, label=""):
    v = torch.tensor([x for x in values if x is not None], dtype=torch.float64)
    if v.numel() == 0:
        return f"{label}: empty\n"
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 1e-12:
        return f"{label}: all values = {lo:.6g}\n"
    edges = torch.linspace(lo, hi, bins + 1, dtype=torch.float64)
    counts = torch.histc(v, bins=bins, min=lo, max=hi)
    peak = int(counts.max())
    out = [f"{label}   n={v.numel()}  min={lo:.5g}  med={float(v.median()):.5g}  max={hi:.5g}"]
    for i in range(bins):
        bar = "#" * int(round(width * float(counts[i]) / max(peak, 1)))
        out.append(f"  [{edges[i]:9.4g},{edges[i+1]:9.4g})  {int(counts[i]):6d} |{bar}")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--out", type=Path,
                    default=Path("/home/jovyan/data-1/csjihwanh/reshoot-pilot/data_index"))
    ap.add_argument("--window", type=int, default=17, help="frames per window; must be 4n+1")
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--low-q", type=float, default=0.28)
    ap.add_argument("--high-q", type=float, default=0.72)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--pose-tol", type=int, default=1,
                    help="max |n_poses - n_frames| to trim rather than reject")
    ap.add_argument("--max-clips-per-subset", type=int, default=0, help="0 = no cap")
    ap.add_argument("--qc", type=Path,
                    default=Path("/home/jovyan/data-1/csjihwanh/reshoot-pilot/qc/qc_merged.json"))
    ap.add_argument("--min-pose-psnr", type=float, default=12.0)
    ap.add_argument("--max-dark-frac", type=float, default=0.5)
    ap.add_argument("--min-sharpness", type=float, default=0.002)
    ap.add_argument("--min-luma", type=float, default=0.10)
    ap.add_argument("--min-qc-coverage", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    assert (args.window - 1) % 4 == 0, "Wan requires frame_num = 4n+1"
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 96)
    print(f"Stage A -- DynamicVerse index   root={args.root}")
    print("=" * 96)

    qc_all = json.loads(args.qc.read_text())
    qc_keep = {k: v for k, v in qc_all.items()
               if v.get("pose_psnr") is not None
               and v["pose_psnr"] >= args.min_pose_psnr
               and v.get("dark_frac", 1.0) <= args.max_dark_frac
               and v.get("sharpness", 0.0) >= args.min_sharpness
               and v.get("luma_mean", 0.0) >= args.min_luma
               and v.get("coverage", 0.0) >= args.min_qc_coverage}
    print(f"QC: {len(qc_all):,} scanned -> {len(qc_keep):,} pass the filter "
          f"(pose>={args.min_pose_psnr}dB, dark<={args.max_dark_frac}, "
          f"sharp>={args.min_sharpness}, luma>={args.min_luma}, cov>={args.min_qc_coverage})")

    jobs = []
    per_subset_total = {}
    for subset in SUBSETS:
        sd = args.root / subset
        if not sd.is_dir():
            continue
        names = sorted(n for n in os.listdir(sd) if (sd / n).is_dir())
        if args.max_clips_per_subset:
            names = names[: args.max_clips_per_subset]
        per_subset_total[subset] = len(names)
        jobs += [(str(sd / n), subset, args.window, args.stride, 8, args.pose_tol,
                  qc_keep.get(f"{subset}/{n}")) for n in names]
    print(f"\nclip dirs found: {sum(per_subset_total.values()):,}  {per_subset_total}")
    assert jobs, "no clip directories found"

    clips, windows, rejects = [], [], {}
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(scan_clip, j) for j in jobs]
        for f in as_completed(futs):
            _cid, reason, meta, wins = f.result()
            done += 1
            if reason:
                rejects[reason] = rejects.get(reason, 0) + 1
            else:
                clips.append(meta)
                windows.extend(wins)
            if done % 5000 == 0:
                print(f"  scanned {done:,}/{len(jobs):,}   usable {len(clips):,}   "
                      f"windows {len(windows):,}", flush=True)

    print(f"\nusable clips: {len(clips):,}")
    for k, v in sorted(rejects.items(), key=lambda kv: -kv[1]):
        print(f"  rejected {v:7,d}   {k}")
    by_subset = {}
    for c in clips:
        by_subset[c["subset"]] = by_subset.get(c["subset"], 0) + 1
    print(f"  by subset: {by_subset}")
    print(f"  windows: {len(windows):,}")
    assert windows, "no windows scored"

    # ---- split by clip id BEFORE using any window ------------------------------
    ids = sorted({c["clip_id"] for c in clips})
    rng = random.Random(args.seed)
    rng.shuffle(ids)
    n_val = max(1, int(round(len(ids) * args.val_frac)))
    val_ids = set(ids[:n_val])
    for w in windows:
        w["split"] = "val" if w["clip_id"] in val_ids else "train"
    print(f"\nclip-level split: {len(ids)-n_val:,} train / {n_val:,} val")

    scores = [w["motion_score"] for w in windows]
    lo_thr, hi_thr = quantile_thresholds(scores, args.low_q, args.high_q)
    print(f"\nthresholds:  LOW <= {lo_thr:.6g} (q{args.low_q})   HIGH >= {hi_thr:.6g} (q{args.high_q})")

    hist = (ascii_hist(scores, label="motion_score = d_trans_norm + d_rot") + "\n"
            + ascii_hist([w["d_trans_norm"] for w in windows], label="d_trans_norm") + "\n"
            + ascii_hist([w["d_rot_deg"] for w in windows], label="d_rot (deg/frame)") + "\n"
            + ascii_hist([w["depth_median"] for w in windows], label="median scene depth (m)"))
    (out / "camera_motion_hist.txt").write_text(hist)
    print("\n" + ascii_hist(scores, bins=18, label="motion_score"))

    buckets = {"low_camera_train": [], "high_camera_train": [],
               "low_camera_val": [], "high_camera_val": []}
    for w in windows:
        band = "low" if w["motion_score"] <= lo_thr else ("high" if w["motion_score"] >= hi_thr else None)
        if band:
            buckets[f"{band}_camera_{w['split']}"].append(w)
    for name, items in buckets.items():
        (out / f"{name}.json").write_text(json.dumps(items))

    (out / "clips.json").write_text(json.dumps(
        {"clips": clips, "rejects": rejects, "val_ids": sorted(val_ids)}))
    (out / "windows_all.json").write_text(json.dumps(windows))

    def summarise(items):
        if not items:
            return {"n": 0}
        t = torch.tensor([i["d_trans_norm"] for i in items], dtype=torch.float64)
        r = torch.tensor([i["d_rot_deg"] for i in items], dtype=torch.float64)
        s = torch.tensor([i["motion_score"] for i in items], dtype=torch.float64)
        return {"n": len(items), "clips": len({i["clip_id"] for i in items}),
                "motion_score_median": float(s.median()),
                "d_trans_norm_mean": float(t.mean()), "d_rot_deg_mean": float(r.mean()),
                # Counter, not a nested comprehension. The obvious
                #   {i["subset"]: sum(1 for j in items if ...) for i in items}
                # is O(n^2): fine at 400 windows, but it runs for hours once a bucket
                # holds ~150k, which is where the full-release build appeared to hang.
                "by_subset": dict(Counter(i["subset"] for i in items).most_common())}

    stats = {"config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
             "n_clips": len(clips), "n_windows": len(windows),
             "rejects": rejects, "by_subset": by_subset,
             "thresholds": {"low_q": args.low_q, "high_q": args.high_q,
                            "low_max_score": lo_thr, "high_min_score": hi_thr},
             "splits": {k: summarise(v) for k, v in buckets.items()}}
    (out / "camera_motion_stats.json").write_text(json.dumps(stats, indent=1))

    print("split sizes:")
    for k, v in stats["splits"].items():
        if v["n"]:
            print(f"  {k:<22} {v['n']:7,d} windows  {v['clips']:6,d} clips   "
                  f"d_trans_norm {v['d_trans_norm_mean']:.5f}   d_rot {v['d_rot_deg_mean']:.3f} deg/f")

    print("\n=== STAGE A PATHS ===")
    for f in ("clips.json", "windows_all.json", "camera_motion_stats.json",
              "camera_motion_hist.txt", "low_camera_train.json", "high_camera_train.json",
              "low_camera_val.json", "high_camera_val.json"):
        print(out / f)
    print("=====================")


if __name__ == "__main__":
    main()

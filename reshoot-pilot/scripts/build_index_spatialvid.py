"""Stage A for SpatialVID-HQ: index clips, score camera motion per window, split LOW/HIGH.

    python scripts/build_index_spatialvid.py --window 17 --stride 8 --workers 48

Writes the same file set, with the same window schema, as scripts/build_index.py, so the
trainer and the fixed-validation builder consume it without knowing which corpus it came
from:

    clips.json  windows_all.json  camera_motion_stats.json  camera_motion_hist.txt
    low_camera_train.json  high_camera_train.json
    low_camera_val.json    high_camera_val.json

Train/val splits by clip id before windows are cut, so windows from one video cannot
straddle the split.

This scan is pure CPU and needs no depth decode: qc_spatialvid.py already recorded the
per-clip median depth and the consistency-maximising `pose_scale`, and re-reading 15 EXR
frames per clip to recover a number already measured would dominate the runtime.

Clip length varies from 11 to 90 annotated frames (mean ~53), so most clips yield several
17-frame windows rather than the single window the fixed-15-frame clips would allow.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rsp.camera_motion import quantile_thresholds, window_motion  # noqa: E402
from rsp.conventions import apply_pose_scale  # noqa: E402
from rsp.spatialvid import DEFAULT_ROOT, load_cameras, read_caption, window_indices  # noqa: E402
from build_index import ascii_hist  # noqa: E402

SUBSET = "spatialvid"


def scan_clip(job):
    """Validate one clip and score all of its windows. Runs in a worker process."""
    ann_dir, window, stride, qc = job
    ann = Path(ann_dir)
    clip_id = f"{SUBSET}/{ann.parent.name}/{ann.name}"
    try:
        if qc is None:
            return clip_id, "failed QC", None, []
        caption = read_caption(ann)
        if not caption:
            return clip_id, "no caption", None, []

        E, _K = load_cameras(ann)
        n = E.shape[0]
        if n < window:
            return clip_id, "too few annotated frames", None, []

        med_d = float(qc.get("depth_med") or 0.0)
        if not np.isfinite(med_d) or med_d <= 1e-3:
            return clip_id, "unusable depth", None, []

        # The QC-recovered scalar reconciles the affine-scaled depth with the poses.
        # Applied to camera centres, and applied BEFORE scoring so the motion statistic
        # is in the same units the trainer will actually warp with.
        pose_scale = float(qc.get("pose_scale", 1.0) or 1.0)
        if pose_scale != 1.0:
            E = apply_pose_scale(E, pose_scale)

        meta = {"clip_id": clip_id, "subset": SUBSET, "path": str(ann),
                "num_frames": n, "height": 720, "width": 1280, "caption": caption}
        out = []
        for wi in window_indices(n, window, stride):
            m = window_motion(E[wi], depth_median=med_d)
            if m["motion_score"] is None or not np.isfinite(m["motion_score"]):
                continue
            out.append({"clip_id": clip_id, "subset": SUBSET, "path": str(ann),
                        "start": wi[0], "frames": wi, "caption": caption,
                        "height": 720, "width": 1280, "pose_scale": pose_scale,
                        "pose_psnr": qc.get("pose_psnr"), **m})
        if not out:
            return clip_id, "no scorable window", None, []
        return clip_id, None, meta, out
    except Exception as exc:                                        # noqa: BLE001
        return clip_id, f"error: {type(exc).__name__}", None, []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--qc", type=Path,
                    default=Path("/home/jovyan/data-1/csjihwanh/reshoot-pilot/qc_spatialvid"))
    ap.add_argument("--out", type=Path,
                    default=Path("/home/jovyan/data-1/csjihwanh/reshoot-pilot/data_index_spatialvid"))
    ap.add_argument("--window", type=int, default=17)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--min-pose-psnr", type=float, default=14.0)
    ap.add_argument("--max-dark-frac", type=float, default=0.5)
    ap.add_argument("--min-luma", type=float, default=0.12)
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--low-q", type=float, default=0.28)
    ap.add_argument("--high-q", type=float, default=0.72)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    # ---- QC gate -----------------------------------------------------------------
    qc_path = args.qc / "qc.json"
    if qc_path.is_file():
        qc_all = json.loads(qc_path.read_text())
    else:                                    # merge shards if the sweep is still running
        qc_all = {}
        for f in sorted((args.qc / "shards").glob("shard_*.json")):
            try:
                qc_all.update(json.loads(f.read_text()))
            except Exception:                                       # noqa: BLE001
                continue
    print(f"QC records: {len(qc_all):,}")

    kept, gate = {}, Counter()
    for key, v in qc_all.items():
        if "reason" in v or v.get("pose_psnr") is None:
            gate["qc error / unscored"] += 1
            continue
        if v["pose_psnr"] < args.min_pose_psnr:
            gate[f"pose_psnr < {args.min_pose_psnr}"] += 1
            continue
        if v.get("dark_frac", 0.0) >= args.max_dark_frac:
            gate["too dark (dark_frac)"] += 1
            continue
        if v.get("luma_mean", 1.0) <= args.min_luma:
            gate["too dark (luma)"] += 1
            continue
        kept[key] = v
    print(f"pass QC gate: {len(kept):,}")
    for k, c in gate.most_common():
        print(f"  rejected {k}: {c:,}")

    jobs = []
    for key, v in kept.items():
        group, cid = key.split("/")
        jobs.append((str(args.root / "annotations" / group / cid),
                     args.window, args.stride, v))
    print(f"clips to index: {len(jobs):,}")

    clips, windows, rejects = [], [], Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(scan_clip, j) for j in jobs]
        for i, f in enumerate(as_completed(futs)):
            cid, reason, meta, ws = f.result()
            if reason:
                rejects[reason] += 1
            else:
                clips.append(meta)
                windows.extend(ws)
            if (i + 1) % 20000 == 0:
                print(f"  {i+1:,}/{len(jobs):,}  clips ok {len(clips):,}  "
                      f"windows {len(windows):,}", flush=True)

    print(f"\nusable clips {len(clips):,}   windows {len(windows):,}")
    for k, c in rejects.most_common(8):
        print(f"  reject {k}: {c:,}")
    if not windows:
        print("no windows -- nothing to write")
        return

    # ---- split by clip id BEFORE using any window ---------------------------------
    ids = sorted({c["clip_id"] for c in clips})
    rng = random.Random(args.seed)
    rng.shuffle(ids)
    n_val = max(1, int(len(ids) * args.val_frac))
    val_ids = set(ids[:n_val])
    for w in windows:
        w["split"] = "val" if w["clip_id"] in val_ids else "train"
    print(f"clip-level split: {len(ids)-n_val:,} train / {n_val:,} val")

    scores = [w["motion_score"] for w in windows]
    lo_thr, hi_thr = quantile_thresholds(scores, args.low_q, args.high_q)
    print(f"thresholds:  LOW <= {lo_thr:.6g} (q{args.low_q})   HIGH >= {hi_thr:.6g} (q{args.high_q})")

    hist = ascii_hist(scores, label="motion_score = d_trans_norm + d_rot")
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
        {"clips": clips, "rejects": dict(rejects), "qc_gate": dict(gate)}))
    (out / "windows_all.json").write_text(json.dumps(windows))

    def summarise(items):
        if not items:
            return {"n": 0}
        s = torch.tensor([i["motion_score"] for i in items], dtype=torch.float64)
        return {"n": len(items), "n_clips": len({i["clip_id"] for i in items}),
                "motion_score_median": float(s.median()),
                "motion_score_min": float(s.min()), "motion_score_max": float(s.max())}

    stats = {"corpus": "SpatialVID-HQ", "window": args.window, "stride": args.stride,
             "qc": {"min_pose_psnr": args.min_pose_psnr,
                    "max_dark_frac": args.max_dark_frac, "min_luma": args.min_luma,
                    "n_qc_records": len(qc_all), "n_pass_gate": len(kept)},
             "n_clips": len(clips), "n_windows": len(windows),
             "thresholds": {"low_q": args.low_q, "high_q": args.high_q,
                            "low_max_score": lo_thr, "high_min_score": hi_thr},
             "splits": {k: summarise(v) for k, v in buckets.items()}}
    (out / "camera_motion_stats.json").write_text(json.dumps(stats, indent=1))

    print("split sizes:")
    for k, v in stats["splits"].items():
        print(f"  {k:<22} {v.get('n', 0):>9,} windows   {v.get('n_clips', 0):>8,} clips")
    print(f"\n{out}")


if __name__ == "__main__":
    main()

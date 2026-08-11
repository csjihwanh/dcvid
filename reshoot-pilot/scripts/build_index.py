"""Stage A: index DynamicVerse, score camera motion per window, write LOW/HIGH splits.

    python scripts/build_index.py --window 17 --stride 8 --low-q 0.28 --high-q 0.72

Writes to <out>/:
    clips.json                  every usable clip + reject reasons
    windows_all.json            every window with its camera-motion statistics
    camera_motion_stats.json    distribution summary + chosen thresholds
    camera_motion_hist.txt      ASCII histograms (no display on this node)
    low_camera_train.json  high_camera_train.json
    low_camera_val.json    high_camera_val.json

Train/val is split by CLIP ID before windows are cut, so two windows from the same
video can never straddle the split.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rsp.camera_motion import quantile_thresholds, window_motion  # noqa: E402
from rsp.dynamicverse import (  # noqa: E402
    DEFAULT_ROOT,
    discover_clips,
    load_cameras,
    load_depth,
    window_indices,
)


def median_depth_for_clip(clip_path: str, num_frames: int, probes: int = 3) -> float:
    """Median metric depth from a few frames -- a clip-level scale, not a per-window one."""
    idx = sorted({0, num_frames // 2, num_frames - 1})[:probes]
    d = load_depth(clip_path, idx)
    d = d[(d > 1e-3) & torch.isfinite(d)]
    return float(d.median()) if d.numel() else 0.0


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
        out.append(f"  [{edges[i]:9.4g},{edges[i+1]:9.4g})  {int(counts[i]):5d} |{bar}")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--out", type=Path,
                    default=Path("/home/jovyan/data-1/csjihwanh/reshoot-pilot/data_index"))
    ap.add_argument("--window", type=int, default=17, help="frames per window; must be 4n+1")
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--low-q", type=float, default=0.28, help="LOW = bottom this quantile")
    ap.add_argument("--high-q", type=float, default=0.72, help="HIGH = top (1-this) quantile")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    assert (args.window - 1) % 4 == 0, "Wan requires frame_num = 4n+1"
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 96)
    print("Stage A -- DynamicVerse index and camera-motion split")
    print("=" * 96)

    clips, rejects = discover_clips(args.root)
    print(f"\nusable clips: {len(clips)}")
    for k, v in sorted(rejects.items(), key=lambda kv: -kv[1]):
        print(f"  rejected {v:5d}   {k}")
    by_subset = {}
    for c in clips:
        by_subset[c.subset] = by_subset.get(c.subset, 0) + 1
    print(f"  by subset: {by_subset}")
    assert clips, "no usable clips found"

    # ---- split by clip id BEFORE windowing -------------------------------------
    ids = sorted(c.clip_id for c in clips)
    rng = random.Random(args.seed)
    rng.shuffle(ids)
    n_val = max(1, int(round(len(ids) * args.val_frac)))
    val_ids = set(ids[:n_val])
    print(f"\nclip-level split: {len(ids)-n_val} train / {n_val} val "
          f"(seed {args.seed}, val_frac {args.val_frac})")

    # ---- windows + motion ------------------------------------------------------
    print(f"\nscoring windows (window={args.window}, stride={args.stride}) ...")
    windows = []
    skipped_depth = 0
    for n, c in enumerate(clips):
        wins = window_indices(c.num_frames, args.window, args.stride)
        if not wins:
            continue
        try:
            med_d = median_depth_for_clip(c.path, c.num_frames)
        except Exception:                                          # noqa: BLE001
            med_d = 0.0
        if med_d <= 1e-6:
            skipped_depth += 1
            continue
        E, K = load_cameras(c.path)
        for w in wins:
            m = window_motion(E[w], depth_median=med_d)
            if m["motion_score"] is None or not torch.isfinite(torch.tensor(m["motion_score"])):
                continue
            windows.append({
                "clip_id": c.clip_id, "subset": c.subset, "path": c.path,
                "start": w[0], "frames": w, "caption": c.caption,
                "height": c.height, "width": c.width,
                "split": "val" if c.clip_id in val_ids else "train",
                **m,
            })
        if (n + 1) % 60 == 0:
            print(f"  {n+1}/{len(clips)} clips, {len(windows)} windows")
    print(f"  total windows: {len(windows)}   (clips skipped for bad depth: {skipped_depth})")
    assert windows, "no windows scored"

    # ---- distribution + thresholds ---------------------------------------------
    scores = [w["motion_score"] for w in windows]
    lo_thr, hi_thr = quantile_thresholds(scores, args.low_q, args.high_q)
    print(f"\nmotion_score thresholds:  LOW <= {lo_thr:.6g} (q{args.low_q})   "
          f"HIGH >= {hi_thr:.6g} (q{args.high_q})")

    hist = (ascii_hist(scores, label="motion_score = d_trans_norm + d_rot") + "\n"
            + ascii_hist([w["d_trans_norm"] for w in windows], label="d_trans_norm") + "\n"
            + ascii_hist([w["d_rot_deg"] for w in windows], label="d_rot (deg/frame)") + "\n"
            + ascii_hist([w["depth_median"] for w in windows], label="median scene depth (m)"))
    (out / "camera_motion_hist.txt").write_text(hist)
    print("\n" + ascii_hist(scores, bins=20, label="motion_score"))

    # ---- emit splits ------------------------------------------------------------
    buckets = {"low_camera_train": [], "high_camera_train": [],
               "low_camera_val": [], "high_camera_val": []}
    for w in windows:
        if w["motion_score"] <= lo_thr:
            band = "low"
        elif w["motion_score"] >= hi_thr:
            band = "high"
        else:
            continue                                    # middle band is discarded by design
        buckets[f"{band}_camera_{w['split']}"].append(w)

    for name, items in buckets.items():
        (out / f"{name}.json").write_text(json.dumps(items, indent=1))

    (out / "clips.json").write_text(json.dumps(
        {"clips": [c.to_json() for c in clips], "rejects": rejects,
         "val_ids": sorted(val_ids)}, indent=1))
    (out / "windows_all.json").write_text(json.dumps(windows, indent=1))

    def summarise(items):
        if not items:
            return {"n": 0}
        s = torch.tensor([i["motion_score"] for i in items], dtype=torch.float64)
        t = torch.tensor([i["d_trans_norm"] for i in items], dtype=torch.float64)
        r = torch.tensor([i["d_rot_deg"] for i in items], dtype=torch.float64)
        return {"n": len(items), "clips": len({i["clip_id"] for i in items}),
                "motion_score_mean": float(s.mean()), "motion_score_median": float(s.median()),
                "d_trans_norm_mean": float(t.mean()), "d_rot_deg_mean": float(r.mean())}

    stats = {
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "n_clips": len(clips), "n_windows": len(windows),
        "rejects": rejects, "by_subset": by_subset,
        "thresholds": {"low_q": args.low_q, "high_q": args.high_q,
                       "low_max_score": lo_thr, "high_min_score": hi_thr},
        "splits": {k: summarise(v) for k, v in buckets.items()},
    }
    (out / "camera_motion_stats.json").write_text(json.dumps(stats, indent=1))

    print("split sizes (windows / distinct clips):")
    for k, v in stats["splits"].items():
        if v["n"]:
            print(f"  {k:<22} {v['n']:5d} windows  {v['clips']:4d} clips   "
                  f"score med {v['motion_score_median']:.4f}   "
                  f"d_trans_norm {v['d_trans_norm_mean']:.4f}   "
                  f"d_rot {v['d_rot_deg_mean']:.3f} deg/frame")
        else:
            print(f"  {k:<22} EMPTY")

    print("\n=== STAGE A PATHS ===")
    for f in ("clips.json", "windows_all.json", "camera_motion_stats.json",
              "camera_motion_hist.txt", "low_camera_train.json", "high_camera_train.json",
              "low_camera_val.json", "high_camera_val.json"):
        print(f"{(out / f)}")
    print("=====================")


if __name__ == "__main__":
    main()

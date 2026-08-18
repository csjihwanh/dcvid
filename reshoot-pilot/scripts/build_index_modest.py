#!/usr/bin/env python
"""Re-split the SpatialVID window index for MODEST camera motion.

The existing high_camera split is defined by one number -- motion_score at or above the
72nd percentile -- and motion_score is monotone in speed, so the split is literally "the
fastest-moving 28% of the corpus". Measured over all 1,154,765 windows:

    median net_disp / depth_median in high_camera : 1.274
    fraction with net_disp / depth_median > 1.0   : 59.9 %
    fraction with net_disp / depth_median > 3.0   : 23.1 %

net_disp/depth_median is the camera's total displacement across the 17-frame window
measured in scene depths. At 1.0 the camera has travelled as far as the scene is deep,
so almost nothing visible in frame 0 is still visible in frame 16; at 3.0 the scene has
been replaced several times over. SpatialVID's own tags agree: 95.4% of a 3,000-clip
sample of high_camera is tagged "forward translate", 26% is "Street Scene" and 9% is
"Mountain Road" -- it is mostly dashcam and vehicle-mounted footage.

That is the wrong material for the reshoot task. The anchor is frame t's own geometry
splatted into a new camera; when the baseline exceeds the scene depth, most of the target
view was never observed, so the anchor is mostly holes (the run's val_anchor_coverage sits
near 0.55) and V_final has to hallucinate the rest no matter how good the geometry is.

What we want instead is real parallax with high overlap: the camera moves enough that
depth matters, and turns enough that the reshoot is not a crop, but stays within a
fraction of the scene depth so the anchor is dense. Hence three gates:

    baseline  = net_disp / depth_median  in [--min-baseline, --max-baseline]
    rotation  = net_rot_deg             >= --min-net-rot-deg
    quality   = pose_psnr               >= --min-pose-psnr

The pose_psnr gate is raised from the 14.0 used to build the original index. pose_psnr is
SpatialVID's own reprojection check of its GT poses and depth against its GT pixels, and
an earlier measurement showed the full oracle anchor scores 16.46 dB against a 16.19 dB
median pose_psnr on the validation windows -- i.e. the pipeline is already at the
annotation ceiling, and the only way to raise the ceiling is to keep better annotations.

Nothing is recomputed: every field this needs is already in windows_all.json, and the
clip-level train/val assignment is carried over verbatim so no clip can straddle it.

  python scripts/build_index_modest.py --out data_index_spatialvid_modest
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def summarise(items: list[dict]) -> dict:
    if not items:
        return {"n": 0}
    srt = lambda k: sorted(w[k] for w in items)          # noqa: E731
    med = lambda v: v[len(v) // 2]                        # noqa: E731
    ms, pp = srt("motion_score"), srt("pose_psnr")
    base = sorted(w["net_disp"] / max(w["depth_median"], 1e-6) for w in items)
    rot = srt("net_rot_deg")
    return {"n": len(items), "n_clips": len(set(w["path"] for w in items)),
            "motion_score_median": med(ms), "motion_score_min": ms[0], "motion_score_max": ms[-1],
            "pose_psnr_median": med(pp), "pose_psnr_min": pp[0],
            "baseline_over_depth_median": med(base), "baseline_over_depth_max": base[-1],
            "net_rot_deg_median": med(rot)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=ROOT / "data_index_spatialvid")
    ap.add_argument("--out", type=Path, default=ROOT / "data_index_spatialvid_modest")
    ap.add_argument("--min-baseline", type=float, default=0.05,
                    help="net_disp/depth_median floor: below this there is no parallax "
                         "and the reshoot degenerates to a homography")
    ap.add_argument("--max-baseline", type=float, default=0.3,
                    help="ceiling: above ~1.0 the scene is fully replaced within the window")
    ap.add_argument("--min-net-rot-deg", type=float, default=3.0,
                    help="the camera must actually turn, not just drive straight")
    ap.add_argument("--max-net-rot-deg", type=float, default=45.0,
                    help="ceiling on total rotation: a whip-pan sweeps the scene out of "
                         "frame as surely as a fast dolly does")
    ap.add_argument("--max-step", type=float, default=0.06,
                    help="cap on the largest single-frame displacement. Total baseline "
                         "can look modest while one lurch inside the window makes the "
                         "splat useless for the frames after it")
    ap.add_argument("--min-pose-psnr", type=float, default=16.0,
                    help="annotation-quality gate; the source index used 14.0")
    ap.add_argument("--low-max-motion", type=float, default=None,
                    help="LOW band ceiling on motion_score; default reuses the source index")
    a = ap.parse_args()

    src_stats = json.loads((a.src / "camera_motion_stats.json").read_text())
    low_thr = a.low_max_motion if a.low_max_motion is not None \
        else src_stats["thresholds"]["low_max_score"]

    W = json.loads((a.src / "windows_all.json").read_text())
    W = W["windows"] if isinstance(W, dict) else W
    print(f"source: {len(W):,} windows", flush=True)

    reject = Counter()
    buckets: dict[str, list[dict]] = {f"{b}_camera_{s}": []
                                      for b in ("low", "high") for s in ("train", "val")}
    for w in W:
        if w["pose_psnr"] < a.min_pose_psnr:
            reject["pose_psnr"] += 1
            continue
        base = w["net_disp"] / max(w["depth_median"], 1e-6)
        w["baseline_over_depth"] = base
        if w["motion_score"] <= low_thr:
            buckets[f"low_camera_{w['split']}"].append(w)
            continue
        if not (a.min_baseline <= base < a.max_baseline):
            reject["baseline"] += 1
            continue
        if not (a.min_net_rot_deg <= w["net_rot_deg"] <= a.max_net_rot_deg):
            reject["net_rot_deg"] += 1
            continue
        if w.get("max_step", 0.0) >= a.max_step:
            reject["max_step"] += 1
            continue
        buckets[f"high_camera_{w['split']}"].append(w)

    print("rejected:", dict(reject), flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    for name, items in buckets.items():
        (a.out / f"{name}.json").write_text(json.dumps(items))
    (a.out / "windows_all.json").write_text(json.dumps(W))
    for f in ("clips.json",):
        if (a.src / f).exists():
            (a.out / f).write_text((a.src / f).read_text())

    stats = {"corpus": src_stats.get("corpus"), "derived_from": str(a.src),
             "window": src_stats.get("window"), "stride": src_stats.get("stride"),
             "gates": {"min_baseline": a.min_baseline, "max_baseline": a.max_baseline,
                       "min_net_rot_deg": a.min_net_rot_deg,
                       "max_net_rot_deg": a.max_net_rot_deg, "max_step": a.max_step,
                       "min_pose_psnr": a.min_pose_psnr, "low_max_motion": low_thr},
             "rejected": dict(reject),
             "splits": {k: summarise(v) for k, v in buckets.items()}}
    (a.out / "camera_motion_stats.json").write_text(json.dumps(stats, indent=1))

    print("\nsplit sizes:")
    for k, v in stats["splits"].items():
        if not v.get("n"):
            print(f"  {k:22s} EMPTY")
            continue
        print(f"  {k:22s} n={v['n']:8,}  clips={v['n_clips']:7,}  "
              f"ms={v['motion_score_median']:.4f}  pp={v['pose_psnr_median']:5.2f}  "
              f"base={v['baseline_over_depth_median']:.3f}  rot={v['net_rot_deg_median']:5.1f}deg")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()

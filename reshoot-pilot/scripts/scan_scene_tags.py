#!/usr/bin/env python
"""Tally SpatialVID's own scene / camera-motion tags over the indexed clips.

The high_camera split is defined purely by motion_score (top 28% of windows), so it is
by construction the most-moving footage in the corpus -- which is exactly where dashcam
and vehicle-mounted shots concentrate. Those are poor material for the reshoot task: a
sustained forward dolly at road speed leaves almost nothing of frame t visible in frame
t+16, so the splat anchor has little to carry and V_final has to hallucinate most of the
frame regardless of how good the geometry is.

SpatialVID ships the labels needed to exclude them without a classifier:
  caption.json  -> CategoryTags.sceneType.{first,second}, MotionTrends[]
  instructions.json -> per-interval verbs ("Dolly In", "Pan Left", "Stay", ...)

This only counts; it changes no index. Run it to see the vocabulary and how much corpus
each candidate filter would cost before committing to one.

  python scripts/scan_scene_tags.py --n 4000 --workers 32
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read_one(path: str) -> dict | None:
    p = Path(path)
    try:
        cap = json.loads((p / "caption.json").read_text())
    except Exception:
        return None
    tags = cap.get("CategoryTags", {}) or {}
    scene = tags.get("sceneType", {}) or {}
    try:
        instr = json.loads((p / "instructions.json").read_text())
    except Exception:
        instr = {}
    verbs = [v for vs in instr.values() for v in (vs if isinstance(vs, list) else [vs])]
    return {
        "path": path,
        "scene1": scene.get("first"),
        "scene2": scene.get("second"),
        "brightness": tags.get("brightness"),
        "timeOfDay": tags.get("timeOfDay"),
        "weather": tags.get("weather"),
        "crowd": tags.get("crowdDensity"),
        "trends": cap.get("MotionTrends", []) or [],
        "verbs": verbs,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-dir", type=Path, default=ROOT / "data_index_spatialvid")
    ap.add_argument("--split", default="high_camera_train")
    ap.add_argument("--n", type=int, default=4000, help="sample size (0 = all)")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "scene_tags")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    wins = json.loads((a.index_dir / f"{a.split}.json").read_text())
    # one record per clip, not per window: tags are a clip property
    by_clip = {}
    for w in wins:
        by_clip.setdefault(w["path"], w)
    paths = list(by_clip)
    if a.n and a.n < len(paths):
        stride = len(paths) // a.n
        paths = paths[::stride][: a.n]
    print(f"{len(wins)} windows -> {len(by_clip)} clips -> sampling {len(paths)}", flush=True)

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        recs = [r for r in ex.map(read_one, paths) if r]
    print(f"read {len(recs)}", flush=True)

    for key in ("scene1", "scene2", "brightness", "timeOfDay", "weather", "crowd"):
        c = Counter(r[key] for r in recs)
        print(f"\n=== {key} ({len(c)} values) ===")
        for k, v in c.most_common(30):
            print(f"  {v:6d}  {100*v/len(recs):5.1f}%  {k}")

    for key in ("trends", "verbs"):
        c = Counter(t for r in recs for t in r[key])
        print(f"\n=== {key} ({len(c)} values, multi-label) ===")
        for k, v in c.most_common(30):
            print(f"  {v:6d}  {100*v/len(recs):5.1f}%  {k}")

    out = a.out / f"{a.split}_tags.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in recs))
    print(f"\nwrote {out}", flush=True)


if __name__ == "__main__":
    main()

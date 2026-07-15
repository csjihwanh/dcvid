#!/usr/bin/env python3
"""Sample a batch of ReST rollout inputs from the OpenVid 10k set.

For each sampled clip: use its first frame as the GEN3C input image, its caption as the
prompt, and assign a camera trajectory (round-robin over a motion-rich set). Writes an
inputs spec consumable by rollout.py, and extracts the first frames to disk.

Usage (cosmos or any env with imageio+pillow):
  python sample_inputs.py --n_items 16 --out_spec inputs.json \
     --frames_dir round0/first_frames --seed 0 [--exclude used_ids.json]
"""
import argparse, os, json, random
import imageio.v3 as iio
from PIL import Image

BASE = "/NHNHOME/datasets/openvid"
IDX = "/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid/experiments/gen3c_rl/openvid_index.json"
TRAJECTORIES = ["clockwise", "counterclockwise", "left", "right", "zoom_in", "zoom_out"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_items", type=int, default=16)
    ap.add_argument("--out_spec", required=True)
    ap.add_argument("--frames_dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--movement_distance", type=float, default=0.25)
    ap.add_argument("--min_aesthetic", type=float, default=4.5)
    ap.add_argument("--exclude", default="")  # json list of already-used video ids
    args = ap.parse_args()

    idx = json.load(open(IDX))
    used = set()
    if args.exclude and os.path.exists(args.exclude):
        used = set(json.load(open(args.exclude)))

    cand = [v for v, m in idx.items()
            if v not in used and m.get("aesthetic", 0) >= args.min_aesthetic]
    rng = random.Random(args.seed)
    rng.shuffle(cand)

    os.makedirs(args.frames_dir, exist_ok=True)
    items, picked = [], []
    for v in cand:
        if len(items) >= args.n_items:
            break
        try:
            frames = iio.imread(f"{BASE}/videos/{v}", plugin="pyav")
        except Exception as e:
            print(f"[sample] skip {v}: {e}", flush=True)
            continue
        imgp = os.path.abspath(os.path.join(args.frames_dir, v + ".png"))
        Image.fromarray(frames[0]).save(imgp)
        traj = TRAJECTORIES[len(items) % len(TRAJECTORIES)]
        items.append({
            "id": v, "image_path": imgp, "prompt": idx[v]["caption"],
            "trajectory": traj, "movement_distance": args.movement_distance,
            "camera_rotation": "center_facing",
        })
        picked.append(v)

    json.dump({"items": items}, open(args.out_spec, "w"))
    json.dump(picked, open(args.out_spec + ".ids", "w"))
    print(f"[sample] wrote {len(items)} inputs -> {args.out_spec}", flush=True)


if __name__ == "__main__":
    main()

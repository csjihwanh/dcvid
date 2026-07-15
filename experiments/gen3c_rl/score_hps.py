#!/usr/bin/env python3
"""HPSv3 reward scorer (runs in HPSv3/.venv).

Reads a spec JSON of items, each with a list of frame image paths + a text prompt,
scores every frame with HPSv3 (mu), aggregates per item, writes a scores JSON.

Usage:
  HPSv3/.venv/bin/python score_hps.py --spec spec.json --out scores.json [--batch 16]

spec.json = {"items": [{"id": str, "frames": [path,...], "prompt": str}, ...]}
out.json  = {"id": {"hps": float, "per_frame": [float,...]}, ...}

HPSv3 is image-only (Qwen2-VL-7B); we score sampled frames and take the mean mu.
"""
import os, json, argparse

# Reuse the shared cosmos HF cache where the 16GB HPSv3 head + Qwen2-VL weights live,
# so we don't re-download 32GB.
_DCVID = "/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid"
os.environ.setdefault("HF_HOME", f"{_DCVID}/cosmos/hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "0")

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    spec = json.load(open(args.spec))
    items = spec["items"]

    from hpsv3 import HPSv3RewardInferencer
    inf = HPSv3RewardInferencer(device="cuda")

    # Flatten to (prompt, frame) pairs, remembering which item each belongs to.
    pairs = []  # (item_idx, frame_path, prompt)
    for i, it in enumerate(items):
        for fp in it["frames"]:
            pairs.append((i, fp, it["prompt"]))

    mus = [None] * len(pairs)
    for s in range(0, len(pairs), args.batch):
        chunk = pairs[s:s + args.batch]
        prompts = [p for (_, _, p) in chunk]
        imgs = [f for (_, f, _) in chunk]
        rewards = inf.reward(imgs, prompts)  # installed sig: reward(image_paths, prompts) -> [mu, sigma]
        for j, r in enumerate(rewards):
            mus[s + j] = float(r[0].item())

    # Aggregate per item.
    per_item = {i: [] for i in range(len(items))}
    for (i, _, _), mu in zip(pairs, mus):
        per_item[i].append(mu)

    out = {}
    for i, it in enumerate(items):
        vals = per_item[i]
        out[it["id"]] = {
            "hps": float(sum(vals) / len(vals)) if vals else 0.0,
            "per_frame": vals,
        }

    json.dump(out, open(args.out, "w"))
    print(f"[score_hps] scored {len(items)} items, {len(pairs)} frames -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

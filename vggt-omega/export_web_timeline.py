# Pack all per-frame point clouds of each scene into one compact binary that a
# three.js page can load ONCE and scrub through instantly (no per-frame reload).
#
# Output layout (under <out>/):
#   index.html              (the viewer, written by write_viewer.py-style template)
#   scenes.json             list of scenes
#   <scene>/meta.json       {num_frames, counts:[...]}
#   <scene>/points.bin      all positions (float32) then all colors (uint8)

import argparse
import json
import os

import numpy as np

import visual_util as vu


def aligned_points(points, extrinsics):
    """Apply the same world alignment used by predictions_to_glb (frame-0 based)."""
    T = np.linalg.inv(extrinsics[0]) @ vu.get_opengl_conversion_matrix()
    flat = points.reshape(-1, 3)
    h = np.concatenate([flat, np.ones((len(flat), 1))], axis=1)
    out = (h @ T.T)[:, :3]
    return out.reshape(points.shape)


def downsample(n, max_points, seed=0):
    if max_points <= 0 or n <= max_points:
        return np.arange(n)
    return np.linspace(0, n - 1, max_points).astype(np.int64)


def export_scene(work_dir, out_dir, max_points):
    npz = os.path.join(work_dir, "predictions.npz")
    if not os.path.exists(npz):
        return None
    d = dict(np.load(npz))
    points = d["world_points_from_depth"]            # (N,H,W,3)
    images = vu._images_to_rgb(d["images"])          # (N,H,W,3) [0,1]
    conf = d["depth_conf"]                            # (N,H,W)
    cam = d["extrinsic"]
    N = points.shape[0]

    extrinsics = np.zeros((N, 4, 4))
    extrinsics[:, :3, :4] = cam
    extrinsics[:, 3, 3] = 1.0
    points = aligned_points(points, extrinsics)

    name = os.path.basename(work_dir)
    scene_out = os.path.join(out_dir, name)
    os.makedirs(scene_out, exist_ok=True)

    counts, fg_counts, pos_blocks, col_blocks = [], [], [], []
    for i in range(N):
        v = points[i].reshape(-1, 3)
        c = (images[i].reshape(-1, 3) * 255).clip(0, 255).astype(np.uint8)
        cf = conf[i].reshape(-1)
        keep = np.isfinite(v).all(axis=1) & np.isfinite(cf) & (cf > 1e-5)
        v, c, cf = v[keep], c[keep], cf[keep]
        idx = downsample(len(v), max_points)
        v, c, cf = v[idx], c[idx], cf[idx]

        # Sort by confidence (high -> low) so a "hide background" toggle can just
        # draw the first fg_count points (the confident foreground) with no rebuild.
        order = np.argsort(-cf)
        v, c, cf = v[order], c[order], cf[order]
        thr = np.percentile(cf, 50.0) if len(cf) else 0.0
        fg_counts.append(int(np.count_nonzero(cf >= thr)))

        counts.append(int(len(v)))
        pos_blocks.append(v.astype("<f4"))
        col_blocks.append(c.astype(np.uint8))

    positions = np.concatenate(pos_blocks) if pos_blocks else np.zeros((0, 3), "<f4")
    colors = np.concatenate(col_blocks) if col_blocks else np.zeros((0, 3), np.uint8)

    with open(os.path.join(scene_out, "points.bin"), "wb") as f:
        f.write(positions.tobytes())   # all positions first (4-byte aligned region)
        f.write(colors.tobytes())      # then all colors

    with open(os.path.join(scene_out, "meta.json"), "w") as f:
        json.dump({"num_frames": N, "counts": counts, "fg_counts": fg_counts,
                   "total": int(sum(counts))}, f)

    print(f"  {name}: {N} frames, {sum(counts)} pts total")
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="demo_outputs", help="Folder of <scene>/predictions.npz")
    ap.add_argument("--out", default="demo_outputs/web")
    ap.add_argument("--max-points-per-frame", type=int, default=120000)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    names = []
    for work_dir in sorted(
        p for p in (os.path.join(args.folder, d) for d in os.listdir(args.folder))
        if os.path.isdir(p) and os.path.exists(os.path.join(p, "predictions.npz"))
    ):
        n = export_scene(work_dir, args.out, args.max_points_per_frame)
        if n:
            names.append(n)

    with open(os.path.join(args.out, "scenes.json"), "w") as f:
        json.dump(names, f)
    print(f"Wrote {len(names)} scenes to {args.out}")


if __name__ == "__main__":
    main()

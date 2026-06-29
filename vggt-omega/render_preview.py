# Render static multi-view snapshots of a GLB point cloud to a PNG (headless).
# Viewable directly in VS Code over SSH -- no display / browser needed.

import argparse
import os

import numpy as np
import trimesh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_points(glb_path, max_points=60000):
    scene = trimesh.load(glb_path)
    verts, cols = [], []
    for g in scene.geometry.values():
        if isinstance(g, trimesh.PointCloud):
            verts.append(np.asarray(g.vertices))
            c = np.asarray(g.colors)[:, :3] if g.colors is not None else None
            cols.append(c)
    if not verts:
        raise SystemExit(f"No point cloud found in {glb_path}")
    v = np.concatenate(verts)
    c = np.concatenate([x for x in cols if x is not None]) if any(x is not None for x in cols) else None
    if len(v) > max_points:
        idx = np.random.default_rng(0).choice(len(v), max_points, replace=False)
        v = v[idx]
        c = c[idx] if c is not None else None
    colors = (c / 255.0) if c is not None else np.full((len(v), 3), 0.5)
    return v, colors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb", required=True)
    ap.add_argument("--output", default=None)
    ap.add_argument("--max-points", type=int, default=60000)
    args = ap.parse_args()

    v, colors = load_points(args.glb, args.max_points)
    # center + robust scale for nice framing
    c = np.median(v, axis=0)
    v = v - c
    r = np.percentile(np.linalg.norm(v, axis=1), 95)

    views = [(20, -60), (20, 30), (20, 120), (80, -90)]
    fig = plt.figure(figsize=(16, 12))
    for i, (elev, azim) in enumerate(views, 1):
        ax = fig.add_subplot(2, 2, i, projection="3d")
        ax.scatter(v[:, 0], v[:, 1], v[:, 2], c=colors, s=0.6, marker=".", linewidths=0)
        ax.set_xlim(-r, r); ax.set_ylim(-r, r); ax.set_zlim(-r, r)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(f"elev={elev}, azim={azim}", fontsize=9)
        ax.set_axis_off()
    fig.suptitle(os.path.basename(args.glb), fontsize=12)
    fig.tight_layout()

    out = args.output or os.path.splitext(args.glb)[0] + "_preview.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(f"Saved preview: {out}")


if __name__ == "__main__":
    main()

# Export one GLB per frame from a cached predictions.npz, all in a single shared
# world frame (aligned to frame 0) so you can scrub through time without the
# scene jumping around. Background is kept by default.

import argparse
import os

import numpy as np
import trimesh
from matplotlib import colormaps

import visual_util as vu


def build_frame_scene(points_i, colors_i, conf_i, extrinsics, frame_idx, keep_bg, conf_thres, max_points):
    verts = points_i.reshape(-1, 3)
    cols = (colors_i.reshape(-1, 3) * 255).clip(0, 255).astype(np.uint8)
    conf = conf_i.reshape(-1)

    mask = np.isfinite(verts).all(axis=1) & np.isfinite(conf)
    if not keep_bg and conf_thres > 0 and np.any(mask):
        thr = np.percentile(conf[mask], conf_thres)
        mask &= conf >= thr
    mask &= conf > 1e-5

    verts, cols = verts[mask], cols[mask]
    verts, cols = vu._limit_points(verts, cols, max_points)

    if verts.size == 0:
        verts = np.zeros((1, 3), np.float32)
        cols = np.full((1, 3), 200, np.uint8)
        ss = 1.0
    else:
        lo, hi = np.percentile(verts, 5, 0), np.percentile(verts, 95, 0)
        ss = float(np.linalg.norm(hi - lo)) or 1.0

    scene = trimesh.Scene()
    scene.add_geometry(trimesh.PointCloud(vertices=verts, colors=cols))

    # Highlight the current frame's camera.
    cmap = colormaps.get_cmap("gist_rainbow")
    c2w = np.linalg.inv(extrinsics[frame_idx])
    rgba = cmap(frame_idx / max(len(extrinsics), 1))
    color = tuple(int(255 * x) for x in rgba[:3])
    vu.integrate_camera_into_scene(scene, c2w, color, ss)

    # Same alignment (frame 0) for every frame -> stable world across the slider.
    return vu.apply_scene_alignment(scene, extrinsics)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True, help="Folder containing predictions.npz")
    ap.add_argument("--keep-background", action="store_true", default=True)
    ap.add_argument("--conf-thres", type=float, default=50.0, help="Used only when not keeping background.")
    ap.add_argument("--max-points-per-frame", type=int, default=300000)
    args = ap.parse_args()

    npz = os.path.join(args.work_dir, "predictions.npz")
    d = dict(np.load(npz))
    points = d["world_points_from_depth"]          # (N,H,W,3) shared world frame
    images = vu._images_to_rgb(d["images"])        # (N,H,W,3) in [0,1]
    conf = d["depth_conf"]                          # (N,H,W)
    cam = d["extrinsic"]                            # (N,3,4)
    N = points.shape[0]

    extrinsics = np.zeros((N, 4, 4))
    extrinsics[:, :3, :4] = cam
    extrinsics[:, 3, 3] = 1.0

    out_dir = os.path.join(args.work_dir, "frames")
    os.makedirs(out_dir, exist_ok=True)
    for i in range(N):
        scene = build_frame_scene(
            points[i], images[i], conf[i], extrinsics, i,
            args.keep_background, args.conf_thres, args.max_points_per_frame,
        )
        out = os.path.join(out_dir, f"frame_{i:03d}.glb")
        scene.export(out)
    print(f"Exported {N} per-frame GLBs to {out_dir}")


if __name__ == "__main__":
    main()

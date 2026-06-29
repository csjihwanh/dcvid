# Convert a VGGT-Omega predictions.npz into GEN3C's "distributed format" directory
# (rgb.mp4 + depth.npz + mask.npz + camera.npz), so GEN3C's gen3c_dynamic.py can
# build its Cache4D from OUR per-frame point clouds instead of its own depth model.
#
# GEN3C reads this dir via load_data_distributed_format():
#   rgb.mp4      -> [T,3,H,W] RGB
#   depth.npz    -> {'depth':  [T,H,W] float32}   (z-depth)
#   mask.npz     -> {'mask':   [T,H,W]}           (valid pixels)
#   camera.npz   -> {'w2c': [T,4,4], 'intrinsics': [T,3,3]}
# All at a single consistent resolution (default 704x1280, the Cosmos model size).

import argparse
import os

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True, help="Folder containing VGGT predictions.npz")
    ap.add_argument("--out", required=True, help="Output GEN3C distributed-format dir")
    ap.add_argument("--height", type=int, default=704)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--conf-mask", type=float, default=0.0,
                    help="If >0, mark pixels with depth_conf below this percentile as invalid.")
    args = ap.parse_args()

    d = np.load(os.path.join(args.work_dir, "predictions.npz"))
    images = d["images"]              # (T,3,h,w) in [0,1]
    depth = d["depth"][..., 0]        # (T,h,w)
    conf = d["depth_conf"]            # (T,h,w)
    extr = d["extrinsic"]             # (T,3,4) world->cam
    intr = d["intrinsic"]             # (T,3,3) for (h,w)
    T, _, h, w = images.shape
    H, W = args.height, args.width
    sx, sy = W / w, H / h

    os.makedirs(args.out, exist_ok=True)

    # --- rgb.mp4 (resized to H,W) ---
    vw = cv2.VideoWriter(os.path.join(args.out, "rgb.mp4"),
                         cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))
    rgb_resized = np.empty((T, H, W, 3), np.uint8)
    for i in range(T):
        rgb = np.transpose(images[i], (1, 2, 0))               # h,w,3 [0,1]
        rgb = (rgb * 255).clip(0, 255).astype(np.uint8)
        rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_LINEAR)
        rgb_resized[i] = rgb
        vw.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    vw.release()

    # --- depth.npz (resized; z-depth values unchanged) ---
    depth_resized = np.empty((T, H, W), np.float32)
    for i in range(T):
        depth_resized[i] = cv2.resize(depth[i], (W, H), interpolation=cv2.INTER_LINEAR)
    np.savez_compressed(os.path.join(args.out, "depth.npz"), depth=depth_resized)

    # --- mask.npz ---
    if args.conf_mask > 0:
        mask = np.empty((T, H, W), np.float32)
        for i in range(T):
            cf = cv2.resize(conf[i], (W, H), interpolation=cv2.INTER_LINEAR)
            thr = np.percentile(cf, args.conf_mask)
            mask[i] = (cf >= thr).astype(np.float32)
    else:
        mask = np.ones((T, H, W), np.float32)
    np.savez_compressed(os.path.join(args.out, "mask.npz"), mask=mask)

    # --- camera.npz (w2c 4x4, intrinsics scaled to H,W) ---
    w2c = np.zeros((T, 4, 4), np.float32)
    w2c[:, :3, :4] = extr
    w2c[:, 3, 3] = 1.0
    K = intr.copy().astype(np.float32)
    K[:, 0, 0] *= sx; K[:, 0, 2] *= sx     # fx, cx
    K[:, 1, 1] *= sy; K[:, 1, 2] *= sy     # fy, cy
    np.savez_compressed(os.path.join(args.out, "camera.npz"), w2c=w2c, intrinsics=K)

    print(f"Wrote GEN3C distributed dir: {args.out}")
    print(f"  frames={T}  resolution={H}x{W}  (from {h}x{w}, scale sx={sx:.3f} sy={sy:.3f})")
    print(f"  depth range [{depth_resized.min():.3f}, {depth_resized.max():.3f}]")


if __name__ == "__main__":
    main()

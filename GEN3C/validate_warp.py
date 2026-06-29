# Render-only validation: build GEN3C's Cache4D from a distributed-format dir
# (here produced from VGGT per-frame point clouds) and render the warped video
# along a moving-camera trajectory -- WITHOUT loading the 7B diffusion model.
# This is the "render our point cloud from a moving camera -> initial video" step.

import argparse
import os

import cv2
import numpy as np
import torch

from cosmos_predict1.diffusion.inference.cache_3d import Cache4D
from cosmos_predict1.diffusion.inference.camera_utils import generate_camera_trajectory
from cosmos_predict1.diffusion.inference.data_loader_utils import load_data_auto_detect


def to_uint8(img):  # img in [-1,1], CHW -> HWC uint8 RGB
    img = ((img + 1.0) * 0.5 * 255.0).clamp(0, 255).byte().cpu().numpy()
    return np.transpose(img, (1, 2, 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--out", required=True, help="Output mp4 path")
    ap.add_argument("--trajectory", default="clockwise")
    ap.add_argument("--camera_rotation", default="center_facing")
    ap.add_argument("--movement_distance", type=float, default=0.3)
    ap.add_argument("--num_frames", type=int, default=121)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--filter_points_threshold", type=float, default=0.05)
    ap.add_argument("--side_by_side", action="store_true", help="Stack input | warped | mask.")
    args = ap.parse_args()

    device = torch.device("cuda")
    image, depth, mask, w2c, intr = load_data_auto_detect(args.input_dir)
    image = image.to(device); depth = depth.to(device); mask = mask.to(device)
    w2c = w2c.to(device).float(); intr = intr.to(device).float()
    T = image.shape[0]
    n = min(args.num_frames, T)
    print(f"Loaded {T} frames {tuple(image.shape[-2:])}; rendering {n}-frame '{args.trajectory}' trajectory.")

    cache = Cache4D(
        input_image=image.clone(),
        input_depth=depth,
        input_mask=mask,
        input_w2c=w2c,
        input_intrinsics=intr,
        filter_points_threshold=args.filter_points_threshold,
        input_format=["F", "C", "H", "W"],
        foreground_masking=False,
    )

    gen_w2cs, gen_intr = generate_camera_trajectory(
        trajectory_type=args.trajectory,
        initial_w2c=w2c,
        initial_intrinsics=intr,
        num_frames=n,
        movement_distance=args.movement_distance,
        camera_rotation=args.camera_rotation,
        center_depth=1.0,
        device=device.type,
    )

    warp_imgs, warp_masks = cache.render_cache(
        gen_w2cs[:, 0:n], gen_intr[:, 0:n], start_frame_idx=0
    )
    # shapes: [B, F, N, C, H, W]
    warp_imgs = warp_imgs[0, :, 0]      # F,C,H,W
    warp_masks = warp_masks[0, :, 0]    # F,1,H,W
    H, W = warp_imgs.shape[-2:]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.side_by_side:
        out_w = W * 3
    else:
        out_w = W
    vw = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (out_w, H))
    for i in range(n):
        warped = to_uint8(warp_imgs[i])
        if args.side_by_side:
            inp = to_uint8(image[min(i, T - 1)])
            m = warp_masks[i, 0].clamp(0, 1).cpu().numpy()
            m = (np.stack([m, m, m], -1) * 255).astype(np.uint8)
            frame = np.concatenate([inp, warped, m], axis=1)
        else:
            frame = warped
        vw.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    vw.release()
    print(f"Wrote warped video: {args.out}  ({n} frames, {H}x{out_w})")


if __name__ == "__main__":
    main()

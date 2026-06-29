# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# Headless CLI: run VGGT-Omega on a local video (or image folder) and export a
# GLB point cloud + camera poses you can open in any 3D viewer.

import argparse
import glob
import os

import cv2
import numpy as np
import torch

from visual_util import predictions_to_glb
from vggt_omega.models import VGGTOmega
from vggt_omega.utils.load_fn import load_and_preprocess_images
from vggt_omega.utils.pose_enc import encoding_to_camera


def extract_frames(video_path: str, out_dir: str, sample_fps: float, max_frames: int) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    video = cv2.VideoCapture(video_path)
    if not video.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = video.get(cv2.CAP_PROP_FPS)
    sample_fps = max(float(sample_fps), 0.1)
    frame_interval = max(int(round((fps if fps and fps > 0 else 1) / sample_fps)), 1)

    paths = []
    frame_idx = saved_idx = 0
    while True:
        ok, frame = video.read()
        if not ok:
            break
        if frame_idx % frame_interval == 0:
            p = os.path.join(out_dir, f"{saved_idx:06d}.png")
            cv2.imwrite(p, frame)
            paths.append(p)
            saved_idx += 1
            if max_frames and saved_idx >= max_frames:
                break
        frame_idx += 1
    video.release()
    print(f"Extracted {len(paths)} frames (source fps={fps:.2f}, every {frame_interval} frames).")
    return sorted(paths)


def unproject_depth_map_to_point_map(depth_map, extrinsic, intrinsic):
    depth = depth_map[..., 0]
    num_frames, height, width = depth.shape

    y, x = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    x = np.broadcast_to(x[None], (num_frames, height, width))
    y = np.broadcast_to(y[None], (num_frames, height, width))

    fx = intrinsic[:, 0, 0][:, None, None]
    fy = intrinsic[:, 1, 1][:, None, None]
    cx = intrinsic[:, 0, 2][:, None, None]
    cy = intrinsic[:, 1, 2][:, None, None]

    camera_points = np.stack(
        [(x - cx) / fx * depth, (y - cy) / fy * depth, depth], axis=-1
    )
    rotation = extrinsic[:, :3, :3]
    translation = extrinsic[:, :3, 3]
    return np.einsum(
        "sij,shwj->shwi",
        np.transpose(rotation, (0, 2, 1)),
        camera_points - translation[:, None, None, :],
    )


def run_model(image_names, model, image_resolution):
    images = load_and_preprocess_images(image_names, image_resolution=image_resolution).to("cuda")
    print(f"Preprocessed images shape: {tuple(images.shape)}")

    with torch.inference_mode():
        predictions = model(images)

    extrinsic, intrinsic = encoding_to_camera(
        predictions["pose_enc"], predictions["images"].shape[-2:]
    )
    predictions["extrinsic"] = extrinsic
    predictions["intrinsic"] = intrinsic

    out = {}
    for key, value in predictions.items():
        if isinstance(value, torch.Tensor):
            value = value.detach().float().cpu().numpy()
            if value.shape[0] == 1:
                value = value[0]
            out[key] = value

    out["world_points_from_depth"] = unproject_depth_map_to_point_map(
        out["depth"], out["extrinsic"], out["intrinsic"]
    )
    torch.cuda.empty_cache()
    return out


def main():
    parser = argparse.ArgumentParser(description="Run VGGT-Omega on a video and export a GLB.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="Path to a local video file.")
    src.add_argument("--images", help="Path to a folder of images.")
    parser.add_argument("--checkpoint", required=True, help="Path to vggt_omega_*.pt checkpoint.")
    parser.add_argument("--output", default=None, help="Output .glb path. Default: alongside input.")
    parser.add_argument("--image-resolution", type=int, default=512)
    parser.add_argument("--sample-fps", type=float, default=1.0, help="Frames/sec to sample from video.")
    parser.add_argument("--max-frames", type=int, default=0, help="Cap on extracted frames (0 = no cap).")
    parser.add_argument("--conf-thres", type=float, default=50.0, help="Confidence percentile threshold.")
    parser.add_argument("--keep-background", action="store_true",
                        help="Keep low-confidence background: forces conf-thres 0 and disables edge filtering.")
    parser.add_argument("--no-edge-filter", action="store_true", help="Disable depth-edge filtering.")
    parser.add_argument("--max-points", type=int, default=1_000_000, help="Max points in the cloud.")
    parser.add_argument("--mask-sky", action="store_true")
    parser.add_argument("--mask-black-bg", action="store_true")
    parser.add_argument("--mask-white-bg", action="store_true")
    parser.add_argument("--no-cam", action="store_true", help="Do not draw camera frustums.")
    parser.add_argument("--work-dir", default=None, help="Where to dump extracted frames / npz.")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required to run VGGT-Omega.")
    if not os.path.isfile(args.checkpoint):
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")

    # Resolve work dir / image list.
    if args.video:
        base = os.path.splitext(os.path.basename(args.video))[0]
        work_dir = args.work_dir or os.path.join("demo_outputs", base)
        image_dir = os.path.join(work_dir, "images")
        image_names = extract_frames(args.video, image_dir, args.sample_fps, args.max_frames)
    else:
        work_dir = args.work_dir or args.images.rstrip("/") + "_out"
        image_dir = args.images
        image_names = sorted(
            glob.glob(os.path.join(image_dir, "*.png"))
            + glob.glob(os.path.join(image_dir, "*.jpg"))
            + glob.glob(os.path.join(image_dir, "*.jpeg"))
        )
    if not image_names:
        raise SystemExit("No frames/images to process.")
    os.makedirs(work_dir, exist_ok=True)

    print(f"Loading checkpoint: {args.checkpoint}")
    model = VGGTOmega().eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    model = model.to("cuda")

    print(f"Running inference on {len(image_names)} frames ...")
    predictions = run_model(image_names, model, args.image_resolution)
    np.savez(os.path.join(work_dir, "predictions.npz"), **predictions)

    conf_thres = max(3.0, args.conf_thres)
    filter_edges = not args.no_edge_filter
    if args.keep_background:
        conf_thres = 0.0
        filter_edges = False

    out_path = args.output or os.path.join(work_dir, f"{os.path.basename(work_dir)}.glb")
    print("Building GLB scene ...")
    # predictions_to_glb looks for <target_dir>/images when masking sky.
    scene = predictions_to_glb(
        predictions,
        conf_thres=conf_thres,
        mask_black_bg=args.mask_black_bg,
        mask_white_bg=args.mask_white_bg,
        show_cam=not args.no_cam,
        mask_sky=args.mask_sky,
        target_dir=work_dir,
        max_points=args.max_points,
        filter_depth_edges=filter_edges,
    )
    scene.export(file_obj=out_path)
    print(f"\nDone. GLB written to: {out_path}")
    print("Open it in any GLB viewer (e.g. https://gltf-viewer.donmccurdy.com, Blender, or VS Code glTF preview).")


if __name__ == "__main__":
    main()

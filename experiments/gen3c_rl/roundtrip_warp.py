#!/usr/bin/env python3
"""Round-trip warp: make a 'warped-like' video AT THE ORIGINAL CAMERA with masked holes.

original video --(warp to a detour camera pose)--> intermediate view (occlusions appear)
              --(warp back to the original pose)--> original-camera video with HOLES.

The holes = regions occluded during the detour that can't be recovered. Output pairs with
the true original as ground truth -> self-supervised inpainting/reshoot data where GT exists.

Uses double_forward_warp + precomputed VGGT depth (GPU-light; runs alongside training).

Usage:
  python roundtrip_warp.py <clip_id> [--detour_traj clockwise] [--detour_dist 0.3] [--out DIR]
"""
import sys, os, glob, json, argparse
import numpy as np, cv2, torch
_D = "/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid"
sys.path.insert(0, f"{_D}/GEN3C"); os.chdir(f"{_D}/GEN3C")
from PIL import Image
from cosmos_predict1.diffusion.inference.forward_warp_utils_pytorch import double_forward_warp
from cosmos_predict1.diffusion.inference.camera_utils import generate_camera_trajectory
from cosmos_predict1.utils.io import save_video

ap = argparse.ArgumentParser()
ap.add_argument("clip")
ap.add_argument("--detour_traj", default="clockwise")
ap.add_argument("--detour_dist", type=float, default=0.3)
ap.add_argument("--num_frames", type=int, default=121)
ap.add_argument("--chunk", type=int, default=16)
ap.add_argument("--out", default=f"{_D}/experiments/gen3c_rl/_verify/roundtrip")
args = ap.parse_args()
H, W, F = 704, 1280, args.num_frames
dev = torch.device("cuda")
VROOT = f"{_D}/experiments/gen3c_rl/runs/vggt4d"
os.makedirs(args.out, exist_ok=True)

# source frames + precomputed depth/intrinsics
g = np.load(f"{VROOT}/{args.clip}/geom.npz")
dep = g["depth"].astype(np.float32)[..., 0]; fh, fw = dep.shape[1], dep.shape[2]
depH = np.stack([cv2.resize(dep[i], (W, H), interpolation=cv2.INTER_NEAREST) for i in range(F)])
K = g["intrinsic"].astype(np.float32).copy(); K[:, 0] *= W / fw; K[:, 1] *= H / fh
fpaths = sorted(glob.glob(f"{VROOT}/{args.clip}/frames/*.png"))[:F]
imgs = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in fpaths]).astype(np.float32) / 255.  # (F,H,W,3) [0,1]

# detour camera poses, relative to the original (identity) view
identity = torch.eye(4, device=dev)
detour_w2c, _ = generate_camera_trajectory(
    trajectory_type=args.detour_traj, initial_w2c=identity, initial_intrinsics=torch.from_numpy(K[0]).to(dev).float(),
    num_frames=F, movement_distance=args.detour_dist, camera_rotation="center_facing",
    center_depth=float(np.clip(np.median(depH), 0.5, 50.0)), device="cuda")
detour_w2c = detour_w2c[0].float()  # (F,4,4)

img_t = torch.from_numpy(imgs).permute(0, 3, 1, 2).to(dev)   # (F,3,H,W)
dep_t = torch.from_numpy(depH).unsqueeze(1).to(dev)          # (F,1,H,W)
K_t = torch.from_numpy(K).to(dev).float()                    # (F,3,3)

roundtrip, mask, detour = [], [], []
for s in range(0, F, args.chunk):
    e = min(s + args.chunk, F)
    tw, twm, w2, m2 = double_forward_warp(
        img_t[s:e], torch.ones(e - s, 1, H, W, device=dev), dep_t[s:e], K_t[s:e], detour_w2c[s:e])
    roundtrip.append(tw.cpu()); mask.append(twm.cpu()); detour.append(w2.cpu())
    del tw, twm, w2, m2; torch.cuda.empty_cache()
roundtrip = torch.cat(roundtrip); mask = torch.cat(mask); detour = torch.cat(detour)


def tovid(t):  # (F,3,H,W) [0,1] with holes at -1 -> uint8 (F,H,W,3), holes black
    return (t.clamp(0, 1).permute(0, 2, 3, 1) * 255).to(torch.uint8).numpy()


orig_u = (img_t.clamp(0, 1).permute(0, 2, 3, 1) * 255).to(torch.uint8).cpu().numpy()
rt_u, det_u = tovid(roundtrip), tovid(detour)
mask_u = (mask.clamp(0, 1).repeat(1, 3, 1, 1).permute(0, 2, 3, 1) * 255).to(torch.uint8).numpy()
for name, v in [("original", orig_u), ("detour", det_u), ("roundtrip_holed", rt_u), ("mask", mask_u)]:
    save_video(video=v, fps=24, H=H, W=W, video_save_quality=5, video_save_path=f"{args.out}/{args.clip}__{name}.mp4")
    Image.fromarray(v[F // 2]).save(f"{args.out}/{args.clip}__{name}.png")

hole = float((mask[:, 0] < 0.5).float().mean())
mid_sat = lambda u: float((u[F // 2].astype(np.float32).max(-1) - u[F // 2].astype(np.float32).min(-1)).mean())
print(f"clip {args.clip[:24]}  detour={args.detour_traj}@{args.detour_dist}", flush=True)
print(f"  hole_fraction (round-trip masked area) = {hole:.1%}", flush=True)
print(f"  saturation: original={mid_sat(orig_u):.1f}  roundtrip={mid_sat(rt_u):.1f}", flush=True)
print(f"  saved original / detour / roundtrip_holed / mask -> {args.out}", flush=True)
print("DONE", flush=True)

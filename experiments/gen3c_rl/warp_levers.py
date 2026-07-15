#!/usr/bin/env python3
"""Test what actually changes warp saturation: image range ([0,1] vs [-1,1]) and camera
motion magnitude. Reuses precomputed VGGT depth (fast). Muted clip = worst case."""
import sys, os, glob, json
import numpy as np, cv2, torch
_DCVID = "/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid"
sys.path.insert(0, f"{_DCVID}/GEN3C"); os.chdir(f"{_DCVID}/GEN3C")
from PIL import Image
from cosmos_predict1.diffusion.inference.cache_3d import Cache4D
from cosmos_predict1.diffusion.inference.camera_utils import generate_camera_trajectory
H, W, F = 704, 1280, 121
dev = torch.device("cuda")
VROOT = f"{_DCVID}/experiments/gen3c_rl/runs/vggt4d"
OUT = f"{_DCVID}/experiments/gen3c_rl/_verify/warpqual"
CLIP = sys.argv[1] if len(sys.argv) > 1 else "GUU0Q4_QmMg_18_58to320.mp4"
item = {x["id"]: x for x in json.load(open(f"{_DCVID}/experiments/gen3c_rl/runs/inputs.json"))["items"]}[CLIP]
traj = item.get("trajectory", "clockwise")

g = np.load(f"{VROOT}/{CLIP}/geom.npz")
dep = g["depth"].astype(np.float32)[..., 0]; fh, fw = dep.shape[1], dep.shape[2]
depH = np.stack([cv2.resize(dep[i], (W, H), interpolation=cv2.INTER_NEAREST) for i in range(F)])
K = g["intrinsic"].astype(np.float32).copy(); K[:, 0] *= W / fw; K[:, 1] *= H / fh
w2c = np.tile(np.eye(4, dtype=np.float32), (F, 1, 1)); w2c[:, :3, :4] = g["extrinsic"]
fpaths = sorted(glob.glob(f"{VROOT}/{CLIP}/frames/*.png"))[:F]
imgs01 = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in fpaths]).astype(np.float32) / 255.0
src_sat = float((imgs01[F//2].max(-1) - imgs01[F//2].min(-1)).mean() * 255)

depth_t = torch.from_numpy(depH).unsqueeze(1).to(dev).float()
K_t = torch.from_numpy(K).to(dev).float(); w2c_t = torch.from_numpy(w2c).to(dev).float()


def run(img_range, md, tag):
    if img_range == "01":
        image = torch.from_numpy(imgs01).permute(0, 3, 1, 2).to(dev)
    else:  # [-1,1] -- the range forward_warp is designed for
        image = torch.from_numpy(imgs01 * 2 - 1).permute(0, 3, 1, 2).to(dev)
    cache = Cache4D(input_image=image, input_depth=depth_t, input_mask=torch.ones_like(depth_t),
                    input_w2c=w2c_t, input_intrinsics=K_t, filter_points_threshold=0.05,
                    input_format=["F", "C", "H", "W"], foreground_masking=False)
    cd = float(np.clip(np.median(depH), 0.5, 50.0))
    gw2c, gK = generate_camera_trajectory(trajectory_type=traj, initial_w2c=w2c_t[0], initial_intrinsics=K_t[0],
        num_frames=F, movement_distance=md, camera_rotation="center_facing", center_depth=cd, device="cuda")
    warp, _ = cache.render_cache(gw2c[:, :F], gK[:, :F], start_frame_idx=0)
    w = warp[0, :, 0].float()
    if img_range == "-11":
        w = (w + 1) / 2  # map back to [0,1] for display/measurement
    wv = (w.clamp(0, 1).permute(0, 2, 3, 1) * 255).to(torch.uint8).cpu().numpy()
    Image.fromarray(wv[F // 2]).save(f"{OUT}/{CLIP}__{tag}.png")
    f = wv[F // 2].astype(np.float32); lum = f.mean(-1)
    sat = float((f.max(-1) - f.min(-1)).mean())
    print(f"[{tag:16s}] sat={sat:5.1f}  lum={f.mean():5.1f}  hole%={float((lum<8).mean()):.0%}", flush=True)


print(f"clip {CLIP[:24]}  source_sat={src_sat:.1f}", flush=True)
run("01", 0.25, "range01_md25")     # current
run("-11", 0.25, "rangeN11_md25")   # correct range for the warp algo
run("01", 0.12, "range01_md12")     # gentler motion
run("01", 0.06, "range01_md06")     # very gentle motion
print("DONE", flush=True)

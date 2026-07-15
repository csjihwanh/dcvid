#!/usr/bin/env python3
"""Compare 4D-warp quality across depth sources: VGGT@512, VGGT@1024, per-frame MoGe.

For one clip, builds the Cache4D dynamic warp along the SAME camera trajectory using each
depth source, saves the warp mp4 + a mid frame, and reports color saturation / brightness /
hole fraction so we can judge which gives a sharp, saturated warp (vs washed-out).
"""
import sys, os, json, glob, tempfile
import numpy as np
import cv2
import torch

_DCVID = "/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid"
_GEN3C = f"{_DCVID}/GEN3C"
sys.path.insert(0, _GEN3C); sys.path.insert(0, f"{_DCVID}/vggt-omega")
os.chdir(_GEN3C)
from PIL import Image
from cosmos_predict1.diffusion.inference.cache_3d import Cache4D
from cosmos_predict1.diffusion.inference.camera_utils import generate_camera_trajectory
from cosmos_predict1.utils.io import save_video

CLIP = sys.argv[1] if len(sys.argv) > 1 else None
OUT = "/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid/experiments/gen3c_rl/_verify/warpqual"
os.makedirs(OUT, exist_ok=True)
H, W, F = 704, 1280, 121
device = torch.device("cuda")
VROOT = f"{_DCVID}/experiments/gen3c_rl/runs/vggt4d"

inputs = json.load(open(f"{_DCVID}/experiments/gen3c_rl/runs/inputs.json"))["items"]
item = next((x for x in inputs if x["id"] == CLIP), inputs[0])
CLIP = item["id"]
print("clip:", CLIP, "traj:", item.get("trajectory"), flush=True)

# frames at HxW
fpaths = sorted(glob.glob(f"{VROOT}/{CLIP}/frames/*.png"))[:F]
imgs = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in fpaths]).astype(np.float32) / 255.0  # (F,H,W,3)
image_t = torch.from_numpy(imgs).permute(0, 3, 1, 2).to(device)  # (F,3,H,W)


def build_and_render(depth_fhw, w2c_f44, K_f33, tag):
    depth_t = torch.from_numpy(depth_fhw).unsqueeze(1).to(device).float()  # (F,1,H,W)
    mask = torch.ones_like(depth_t)
    cache = Cache4D(input_image=image_t, input_depth=depth_t, input_mask=mask,
                    input_w2c=torch.from_numpy(w2c_f44).to(device).float(),
                    input_intrinsics=torch.from_numpy(K_f33).to(device).float(),
                    filter_points_threshold=0.05, input_format=["F", "C", "H", "W"], foreground_masking=False)
    cd = float(np.clip(np.median(depth_fhw), 0.5, 50.0))
    gw2c, gK = generate_camera_trajectory(
        trajectory_type=item.get("trajectory", "clockwise"),
        initial_w2c=torch.from_numpy(w2c_f44[0]).to(device).float(),
        initial_intrinsics=torch.from_numpy(K_f33[0]).to(device).float(),
        num_frames=F, movement_distance=0.25, camera_rotation="center_facing", center_depth=cd, device="cuda")
    warp, _ = cache.render_cache(gw2c[:, :F], gK[:, :F], start_frame_idx=0)
    wv = (warp[0, :, 0].float().clamp(0, 1).permute(0, 2, 3, 1) * 255).to(torch.uint8).cpu().numpy()  # (F,H,W,3)
    save_video(video=wv, fps=24, H=H, W=W, video_save_quality=5, video_save_path=f"{OUT}/warp_{tag}.mp4")
    Image.fromarray(wv[F // 2]).save(f"{OUT}/frame_{tag}.png")
    f = wv[F // 2].astype(np.float32)
    lum = f.mean(-1); sat = (f.max(-1) - f.min(-1))
    print(f"[{tag:12s}] mean_lum={f.mean():6.1f}  saturation={sat.mean():5.1f}  hole%={float((lum<8).mean()):.1%}  "
          f"depth_res={depth_fhw.shape[1]}x{depth_fhw.shape[2]}", flush=True)


# ---- VGGT at multiple resolutions ----
from vggt_omega.models import VGGTOmega
import run_video
vggt = VGGTOmega().eval()
vggt.load_state_dict(torch.load(f"{_DCVID}/vggt-omega/checkpoints/vggt_omega_1b_512.pt", map_location="cpu"))
vggt = vggt.to("cuda")
for res in [512, 1024]:
    try:
        with torch.no_grad():
            pred = run_video.run_model(fpaths, vggt, res)
        dep = np.asarray(pred["depth"]).astype(np.float32)[..., 0]  # (F,h,w)
        fh, fw = dep.shape[1], dep.shape[2]
        depH = np.stack([cv2.resize(dep[i], (W, H), interpolation=cv2.INTER_NEAREST) for i in range(F)])
        K = np.asarray(pred["intrinsic"]).astype(np.float32).copy(); K[:, 0] *= (W / fw); K[:, 1] *= (H / fh)
        w2c = np.tile(np.eye(4, dtype=np.float32), (F, 1, 1)); w2c[:, :3, :4] = np.asarray(pred["extrinsic"])
        build_and_render(depH, w2c, K, f"vggt{res}")
    except torch.cuda.OutOfMemoryError:
        print(f"[vggt{res}] OOM", flush=True); torch.cuda.empty_cache()
del vggt; torch.cuda.empty_cache()

# ---- per-frame MoGe ----
from moge.model.v1 import MoGeModel
moge = MoGeModel.from_pretrained("Ruicheng/moge-vitl").to(device).eval()
deps, Ks = [], []
for i in range(F):
    with torch.no_grad():
        out = moge.infer(image_t[i])  # expects (3,H,W) in [0,1]
    d = out["depth"].float().cpu().numpy()  # (H,W)
    d = np.nan_to_num(d, nan=float(np.nanmedian(d[np.isfinite(d)])) if np.isfinite(d).any() else 1.0)
    deps.append(d)
    Ki = out["intrinsics"].float().cpu().numpy()  # normalized 3x3
    Ki = Ki.copy(); Ki[0] *= W; Ki[1] *= H
    Ks.append(Ki)
depH = np.stack(deps).astype(np.float32)              # (F,H,W)
K = np.stack(Ks).astype(np.float32)
w2c = np.tile(np.eye(4, dtype=np.float32), (F, 1, 1))  # static camera -> identity poses
build_and_render(depH, w2c, K, "moge")
print("saved warps + mid frames to", OUT, flush=True)

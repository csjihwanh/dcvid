#!/usr/bin/env python3
"""Clean same-clip warp comparison: for each clip, render VGGT@512 and per-frame MoGe
warps, save clip+source-tagged mid frames, report saturation. No filename collisions."""
import sys, os, json, glob
import numpy as np, cv2, torch
_DCVID = "/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid"
sys.path.insert(0, f"{_DCVID}/GEN3C"); sys.path.insert(0, f"{_DCVID}/vggt-omega")
os.chdir(f"{_DCVID}/GEN3C")
from PIL import Image
from cosmos_predict1.diffusion.inference.cache_3d import Cache4D
from cosmos_predict1.diffusion.inference.camera_utils import generate_camera_trajectory
OUT = f"{_DCVID}/experiments/gen3c_rl/_verify/warpqual"; os.makedirs(OUT, exist_ok=True)
H, W, F = 704, 1280, 121
device = torch.device("cuda")
VROOT = f"{_DCVID}/experiments/gen3c_rl/runs/vggt4d"
inputs = {x["id"]: x for x in json.load(open(f"{_DCVID}/experiments/gen3c_rl/runs/inputs.json"))["items"]}
CLIPS = sys.argv[1:] if len(sys.argv) > 1 else list(inputs)[:2]

from vggt_omega.models import VGGTOmega
import run_video
vggt = VGGTOmega().eval(); vggt.load_state_dict(torch.load(f"{_DCVID}/vggt-omega/checkpoints/vggt_omega_1b_512.pt", map_location="cpu")); vggt = vggt.to("cuda")
from moge.model.v1 import MoGeModel
moge = MoGeModel.from_pretrained("Ruicheng/moge-vitl").to(device).eval()


def render(image_t, depth_fhw, w2c, K, traj):
    depth_t = torch.from_numpy(depth_fhw).unsqueeze(1).to(device).float()
    cache = Cache4D(input_image=image_t, input_depth=depth_t, input_mask=torch.ones_like(depth_t),
                    input_w2c=torch.from_numpy(w2c).to(device).float(), input_intrinsics=torch.from_numpy(K).to(device).float(),
                    filter_points_threshold=0.05, input_format=["F", "C", "H", "W"], foreground_masking=False)
    cd = float(np.clip(np.median(depth_fhw), 0.5, 50.0))
    gw2c, gK = generate_camera_trajectory(trajectory_type=traj, initial_w2c=torch.from_numpy(w2c[0]).to(device).float(),
        initial_intrinsics=torch.from_numpy(K[0]).to(device).float(), num_frames=F, movement_distance=0.25,
        camera_rotation="center_facing", center_depth=cd, device="cuda")
    warp, _ = cache.render_cache(gw2c[:, :F], gK[:, :F], start_frame_idx=0)
    return (warp[0, :, 0].float().clamp(0, 1).permute(0, 2, 3, 1) * 255).to(torch.uint8).cpu().numpy()


for clip in CLIPS:
    item = inputs[clip]; traj = item.get("trajectory", "clockwise")
    fpaths = sorted(glob.glob(f"{VROOT}/{clip}/frames/*.png"))[:F]
    imgs = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in fpaths]).astype(np.float32) / 255.0
    image_t = torch.from_numpy(imgs).permute(0, 3, 1, 2).to(device)
    src_sat = float((imgs[F // 2].max(-1) - imgs[F // 2].min(-1)).mean() * 255)
    # VGGT@512
    with torch.no_grad():
        pred = run_video.run_model(fpaths, vggt, 512)
    dep = np.asarray(pred["depth"]).astype(np.float32)[..., 0]; fh, fw = dep.shape[1], dep.shape[2]
    depH = np.stack([cv2.resize(dep[i], (W, H), interpolation=cv2.INTER_NEAREST) for i in range(F)])
    K = np.asarray(pred["intrinsic"]).astype(np.float32).copy(); K[:, 0] *= W / fw; K[:, 1] *= H / fh
    w2c = np.tile(np.eye(4, dtype=np.float32), (F, 1, 1)); w2c[:, :3, :4] = np.asarray(pred["extrinsic"])
    wv = render(image_t, depH, w2c, K, traj)
    Image.fromarray(wv[F // 2]).save(f"{OUT}/{clip}__vggt.png")
    vg_sat = float((wv[F // 2].max(-1).astype(float) - wv[F // 2].min(-1)).mean())
    # MoGe per-frame
    deps, Ks = [], []
    for i in range(F):
        with torch.no_grad():
            o = moge.infer(image_t[i])
        d = o["depth"].float().cpu().numpy(); d = np.nan_to_num(d, nan=1.0)
        deps.append(d); Ki = o["intrinsics"].float().cpu().numpy().copy(); Ki[0] *= W; Ki[1] *= H; Ks.append(Ki)
    wv2 = render(image_t, np.stack(deps).astype(np.float32), np.tile(np.eye(4, dtype=np.float32), (F, 1, 1)), np.stack(Ks).astype(np.float32), traj)
    Image.fromarray(wv2[F // 2]).save(f"{OUT}/{clip}__moge.png")
    mg_sat = float((wv2[F // 2].max(-1).astype(float) - wv2[F // 2].min(-1)).mean())
    print(f"{clip[:28]:28s} src_sat={src_sat:5.1f} | VGGT_warp_sat={vg_sat:5.1f} | MoGe_warp_sat={mg_sat:5.1f}", flush=True)
print("DONE", flush=True)

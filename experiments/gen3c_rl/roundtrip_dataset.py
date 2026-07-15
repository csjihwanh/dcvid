#!/usr/bin/env python3
"""Generate a round-trip-warp dataset over all input clips.

Per clip: warp original -> a random detour camera pose (dist in [0.05,0.10], random
direction) -> back to original camera, producing an original-camera video with masked
holes, paired with the true original as ground truth. GPU-light (precomputed depth).

Output per clip in <out>/<clip>/: original.mp4, roundtrip_holed.mp4, mask.mp4
plus <out>/manifest.json with per-clip detour params + hole fraction.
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
ap.add_argument("--inputs", default=f"{_D}/experiments/gen3c_rl/runs/inputs.json")
ap.add_argument("--vggt_root", default=f"{_D}/experiments/gen3c_rl/runs/vggt4d")
ap.add_argument("--out", default=f"{_D}/experiments/gen3c_rl/roundtrip_dataset")
ap.add_argument("--dist_lo", type=float, default=0.05)
ap.add_argument("--dist_hi", type=float, default=0.10)
ap.add_argument("--num_frames", type=int, default=121)
ap.add_argument("--chunk", type=int, default=16)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
H, W, F = 704, 1280, args.num_frames
dev = torch.device("cuda")
os.makedirs(args.out, exist_ok=True)
TRAJ = ["clockwise", "counterclockwise", "left", "right", "up", "down"]
rng = np.random.RandomState(args.seed)
clips = [x["id"] for x in json.load(open(args.inputs))["items"]]
manifest = []

for ci, clip in enumerate(clips):
    npz = f"{args.vggt_root}/{clip}/geom.npz"
    if not os.path.exists(npz):
        print(f"[rt] skip {clip} (no depth)", flush=True); continue
    g = np.load(npz)
    dep = g["depth"].astype(np.float32)[..., 0]; fh, fw = dep.shape[1], dep.shape[2]
    depH = np.stack([cv2.resize(dep[i], (W, H), interpolation=cv2.INTER_NEAREST) for i in range(F)])
    K = g["intrinsic"].astype(np.float32).copy(); K[:, 0] *= W / fw; K[:, 1] *= H / fh
    fpaths = sorted(glob.glob(f"{args.vggt_root}/{clip}/frames/*.png"))[:F]
    imgs = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in fpaths]).astype(np.float32) / 255.

    dist = float(rng.uniform(args.dist_lo, args.dist_hi))
    traj = TRAJ[rng.randint(len(TRAJ))]
    identity = torch.eye(4, device=dev)
    detour_w2c, _ = generate_camera_trajectory(
        trajectory_type=traj, initial_w2c=identity, initial_intrinsics=torch.from_numpy(K[0]).to(dev).float(),
        num_frames=F, movement_distance=dist, camera_rotation="center_facing",
        center_depth=float(np.clip(np.median(depH), 0.5, 50.0)), device="cuda")
    detour_w2c = detour_w2c[0].float()

    img_t = torch.from_numpy(imgs).permute(0, 3, 1, 2).to(dev)
    dep_t = torch.from_numpy(depH).unsqueeze(1).to(dev)
    K_t = torch.from_numpy(K).to(dev).float()
    rt, mk = [], []
    for s in range(0, F, args.chunk):
        e = min(s + args.chunk, F)
        tw, twm, _, _ = double_forward_warp(img_t[s:e], torch.ones(e - s, 1, H, W, device=dev), dep_t[s:e], K_t[s:e], detour_w2c[s:e])
        rt.append(tw.cpu()); mk.append(twm.cpu()); del tw, twm; torch.cuda.empty_cache()
    rt = torch.cat(rt); mk = torch.cat(mk)

    cdir = os.path.join(args.out, clip); os.makedirs(cdir, exist_ok=True)
    orig_u = (img_t.clamp(0, 1).permute(0, 2, 3, 1) * 255).to(torch.uint8).cpu().numpy()
    rt_u = (rt.clamp(0, 1).permute(0, 2, 3, 1) * 255).to(torch.uint8).numpy()
    mk_u = (mk.clamp(0, 1).repeat(1, 3, 1, 1).permute(0, 2, 3, 1) * 255).to(torch.uint8).numpy()
    save_video(video=orig_u, fps=24, H=H, W=W, video_save_quality=6, video_save_path=f"{cdir}/original.mp4")
    save_video(video=rt_u, fps=24, H=H, W=W, video_save_quality=6, video_save_path=f"{cdir}/roundtrip_holed.mp4")
    save_video(video=mk_u, fps=24, H=H, W=W, video_save_quality=6, video_save_path=f"{cdir}/mask.mp4")
    hole = float((mk[:, 0] < 0.5).float().mean())
    manifest.append({"clip": clip, "detour_traj": traj, "detour_dist": round(dist, 4), "hole_fraction": round(hole, 4)})
    print(f"[rt] {ci+1}/{len(clips)} {clip[:22]:22s} traj={traj:16s} dist={dist:.3f} holes={hole:.1%}", flush=True)

json.dump(manifest, open(f"{args.out}/manifest.json", "w"), indent=2)
print(f"[rt] DONE -> {args.out} ({len(manifest)} clips)", flush=True)

#!/usr/bin/env python3
"""Precompute per-frame 4D geometry (VGGT-Omega) for the ReST input clips.

For each input clip: sample NUM_FRAMES frames evenly, save them at the GEN3C output
resolution (H,W), and run VGGT-Omega to get per-frame depth + world-to-camera pose +
intrinsics. This is the source 4D point cloud used to build a Cache4D so the reshoot
keeps the scene DYNAMIC (target frame t warps from source frame t), instead of the
frozen single-frame Cache3D path.

Output per clip in <out>/<id>/: frames/f000.png..  and  geom.npz
  geom.npz keys: depth (F,h,w,1) fp16, extrinsic (F,3,4) w2c fp32, intrinsic (F,3,3) fp32
  (h,w = VGGT preprocess resolution; rescale K to (H,W) at load time)

Usage (cosmos env, 1 GPU):
  python precompute_inputs_4d.py --inputs runs/inputs.json --out runs/vggt4d --num_frames 121 --height 704 --width 1280
"""
import argparse, os, sys, json, tempfile
import numpy as np
import torch

_DCVID = "/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid"
sys.path.insert(0, f"{_DCVID}/vggt-omega")
import imageio.v3 as iio
from PIL import Image

OPENVID = "/NHNHOME/datasets/openvid/videos"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num_frames", type=int, default=121)
    ap.add_argument("--height", type=int, default=704)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--res", type=int, default=512)
    args = ap.parse_args()

    from vggt_omega.models import VGGTOmega
    import run_video
    CKPT = f"{_DCVID}/vggt-omega/checkpoints/vggt_omega_1b_512.pt"
    model = VGGTOmega().eval()
    model.load_state_dict(torch.load(CKPT, map_location="cpu"))
    model = model.to("cuda")

    items = json.load(open(args.inputs))["items"]
    os.makedirs(args.out, exist_ok=True)
    for it in items:
        iid = it["id"]
        odir = os.path.join(args.out, iid)
        if os.path.exists(os.path.join(odir, "geom.npz")):
            print(f"[4d] skip {iid} (done)", flush=True); continue
        fdir = os.path.join(odir, "frames"); os.makedirs(fdir, exist_ok=True)
        vid = iio.imread(os.path.join(OPENVID, iid), plugin="pyav")  # (T,H,W,3)
        sel = [int(x) for x in np.linspace(0, len(vid) - 1, args.num_frames)]
        # save frames at GEN3C output resolution (W,H)
        fpaths = []
        for i, s in enumerate(sel):
            im = Image.fromarray(vid[s]).resize((args.width, args.height), Image.BILINEAR)
            p = os.path.join(fdir, f"f{i:03d}.png"); im.save(p); fpaths.append(p)
        # VGGT on those exact frames (its own internal preprocess/resolution)
        with torch.no_grad():
            pred = run_video.run_model(fpaths, model, args.res)
        np.savez_compressed(
            os.path.join(odir, "geom.npz"),
            depth=np.asarray(pred["depth"]).astype(np.float16),        # (F,h,w,1)
            extrinsic=np.asarray(pred["extrinsic"]).astype(np.float32),  # (F,3,4) w2c
            intrinsic=np.asarray(pred["intrinsic"]).astype(np.float32),  # (F,3,3) at (h,w)
        )
        ext = np.asarray(pred["extrinsic"])
        print(f"[4d] {iid}: {args.num_frames}f, depth {np.asarray(pred['depth']).shape}, "
              f"ext {ext.shape}", flush=True)
    print("[4d] done", flush=True)


if __name__ == "__main__":
    main()

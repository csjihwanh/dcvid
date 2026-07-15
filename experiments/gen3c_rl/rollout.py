#!/usr/bin/env python3
"""GEN3C rollout generator for ReST (runs in the cosmos-predict1 conda env).

Loads the Gen3cPipeline + MoGe once, then for each input (image + prompt + camera
trajectory) generates N seeded samples. For each sample it saves an mp4 and K evenly
sampled frames (for the reward scorers); per input it saves the TARGET per-frame
world-to-camera poses (sampled at the same K indices) which are the ground truth for
the geometric camera-adherence reward.

Usage (in cosmos env):
  python rollout.py --spec inputs.json --out_dir round0/rollouts \
     --n_samples 4 --seed_base 1000 --height 512 --width 896 \
     --num_steps 20 --num_frames 121 --score_frames 8

inputs.json = {"items": [{"id": str, "image_path": str, "prompt": str,
                          "trajectory": str, "movement_distance": float,
                          "camera_rotation": str}, ...]}

Writes out_dir/rollouts.json = {"samples": [
   {"item_id","sample_id","seed","prompt","frames":[abs png paths],
    "mp4": path, "target_w2c_npy": path}, ...]}
"""
import argparse, os, json, sys
import numpy as np
import torch

_GEN3C = "/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid/GEN3C"
sys.path.insert(0, _GEN3C)
os.chdir(_GEN3C)  # checkpoints/ paths are relative to the repo root

from moge.model.v1 import MoGeModel
from PIL import Image
from cosmos_predict1.diffusion.inference.gen3c_pipeline import Gen3cPipeline
from cosmos_predict1.diffusion.inference.cache_3d import Cache3D_Buffer
from cosmos_predict1.diffusion.inference.camera_utils import generate_camera_trajectory
from cosmos_predict1.diffusion.inference.gen3c_single_image import _predict_moge_depth
from cosmos_predict1.utils import misc
from cosmos_predict1.utils.io import save_video


def build_pipeline(args, device):
    pipeline = Gen3cPipeline(
        inference_type="video2world",
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_name="Gen3C-Cosmos-7B",
        prompt_upsampler_dir=None,
        enable_prompt_upsampler=False,
        offload_network=False,
        offload_tokenizer=False,
        offload_text_encoder_model=False,
        offload_prompt_upsampler=True,
        offload_guardrail_models=True,
        disable_guardrail=True,
        disable_prompt_encoder=False,   # keep T5 text conditioning (captions matter)
        guidance=args.guidance,
        num_steps=args.num_steps,
        height=args.height,
        width=args.width,
        fps=args.fps,
        num_video_frames=args.num_frames,
        seed=args.seed_base,
    )
    return pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--checkpoint_dir", default="checkpoints")
    ap.add_argument("--n_samples", type=int, default=4)
    ap.add_argument("--seed_base", type=int, default=1000)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--width", type=int, default=896)
    ap.add_argument("--num_steps", type=int, default=20)
    ap.add_argument("--num_frames", type=int, default=121)
    ap.add_argument("--guidance", type=float, default=1.0)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--score_frames", type=int, default=8)
    ap.add_argument("--negative_prompt", default="")
    ap.add_argument("--movement_distance", type=float, default=0.3)
    args = ap.parse_args()

    device = torch.device("cuda")
    spec = json.load(open(args.spec))
    items = spec["items"]
    os.makedirs(args.out_dir, exist_ok=True)

    pipeline = build_pipeline(args, device)
    frame_buffer_max = pipeline.model.frame_buffer_max
    sample_n_frames = pipeline.model.chunk_size
    moge_model = MoGeModel.from_pretrained("Ruicheng/moge-vitl").to(device)

    # frame indices to sample for scoring (evenly spaced over the clip)
    sel = [int(x) for x in np.linspace(0, args.num_frames - 1, args.score_frames)]

    samples = []
    for it in items:
        iid = it["id"]
        img_path = it["image_path"]
        prompt = it.get("prompt", "")
        traj = it.get("trajectory", "clockwise")
        mv = float(it.get("movement_distance", args.movement_distance))
        cam_rot = it.get("camera_rotation", "center_facing")

        misc.set_random_seed(args.seed_base)
        generator = torch.Generator(device=device).manual_seed(args.seed_base)

        (moge_image, moge_depth, moge_mask, moge_w2c, moge_K) = _predict_moge_depth(
            img_path, args.height, args.width, device, moge_model
        )
        cache = Cache3D_Buffer(
            frame_buffer_max=frame_buffer_max,
            generator=generator,
            noise_aug_strength=0.0,
            input_image=moge_image[:, 0].clone(),
            input_depth=moge_depth[:, 0],
            input_w2c=moge_w2c[:, 0],
            input_intrinsics=moge_K[:, 0],
            filter_points_threshold=0.05,
            foreground_masking=False,
        )
        generated_w2cs, generated_K = generate_camera_trajectory(
            trajectory_type=traj,
            initial_w2c=moge_w2c[0, 0],
            initial_intrinsics=moge_K[0, 0],
            num_frames=args.num_frames,
            movement_distance=mv,
            camera_rotation=cam_rot,
            center_depth=1.0,
            device=device.type,
        )
        rendered_warp_images, rendered_warp_masks = cache.render_cache(
            generated_w2cs[:, 0:sample_n_frames],
            generated_K[:, 0:sample_n_frames],
        )

        item_dir = os.path.join(args.out_dir, iid)
        os.makedirs(item_dir, exist_ok=True)
        # save target poses sampled at the scoring indices (GT for geo reward)
        tgt_w2c_sampled = generated_w2cs[0, sel].detach().cpu().numpy()  # (K,4,4)
        tgt_npy = os.path.join(item_dir, "target_w2c.npy")
        np.save(tgt_npy, tgt_w2c_sampled)

        for k in range(args.n_samples):
            seed = args.seed_base + k
            pipeline.seed = seed
            out = pipeline.generate(
                prompt=prompt,
                image_path=img_path,
                negative_prompt=args.negative_prompt,
                rendered_warp_images=rendered_warp_images,
                rendered_warp_masks=rendered_warp_masks,
            )
            if out is None:
                print(f"[rollout] {iid} seed{seed}: guardrail/None, skip", flush=True)
                continue
            video, _ = out  # uint8 (T,H,W,C) 0-255
            sdir = os.path.join(item_dir, f"s{seed}")
            os.makedirs(sdir, exist_ok=True)
            mp4 = os.path.join(sdir, "video.mp4")
            save_video(video=video, fps=args.fps, H=video.shape[1], W=video.shape[2],
                       video_save_quality=5, video_save_path=mp4)
            frame_paths = []
            for j, s in enumerate(sel):
                fp = os.path.join(sdir, f"f{j:03d}.png")
                Image.fromarray(video[s]).save(fp)
                frame_paths.append(os.path.abspath(fp))
            samples.append({
                "item_id": iid, "sample_id": f"{iid}/s{seed}", "seed": seed,
                "prompt": prompt, "frames": frame_paths,
                "mp4": os.path.abspath(mp4), "target_w2c_npy": os.path.abspath(tgt_npy),
                "trajectory": traj, "movement_distance": mv, "camera_rotation": cam_rot,
            })
            print(f"[rollout] {iid} seed{seed} done -> {mp4}", flush=True)

    json.dump({"samples": samples}, open(os.path.join(args.out_dir, "rollouts.json"), "w"))
    print(f"[rollout] wrote {len(samples)} samples -> {args.out_dir}/rollouts.json", flush=True)


if __name__ == "__main__":
    main()

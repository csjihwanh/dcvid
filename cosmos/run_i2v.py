#!/usr/bin/env python
"""Cosmos 3 (Cosmos3-Nano) image-to-video batch inference.

Runs the same 4 scenes used for the other dcvid methods (GEN3C / EPiC /
Voyager / UCPE). Input images live in ./inputs/<scene>.png and prompts in
./prompts.json. Outputs go to ./outputs/cosmos3_<scene>_i2v.mp4.

Usage:
    source .venv/bin/activate
    python run_i2v.py                      # all scenes
    python run_i2v.py --scenes rocket water
    python run_i2v.py --num-frames 189 --steps 35
"""
import argparse
import json
import os
from pathlib import Path

import torch
from diffusers import Cosmos3OmniPipeline
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
from diffusers.utils import export_to_video, load_image

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="nvidia/Cosmos3-Nano")
    p.add_argument("--scenes", nargs="*", default=None, help="subset of scenes; default = all in prompts.json")
    p.add_argument("--num-frames", type=int, default=189, help="189 frames ~= 7.9s @ 24fps")
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--steps", type=int, default=35)
    p.add_argument("--guidance", type=float, default=6.0)
    p.add_argument("--flow-shift", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--negative-prompt", default="")
    p.add_argument("--no-guardrail", action="store_true", help="disable safety checker (needs no gated guardrail repo)")
    p.add_argument("--outdir", default=str(HERE / "outputs"))
    args = p.parse_args()

    prompts = json.loads((HERE / "prompts.json").read_text())
    scenes = args.scenes or list(prompts)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model} ...")
    pipe = Cosmos3OmniPipeline.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda",
        enable_safety_checker=not args.no_guardrail,
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=args.flow_shift)

    for scene in scenes:
        if scene not in prompts:
            print(f"!! no prompt for '{scene}', skipping")
            continue
        img_path = HERE / "inputs" / f"{scene}.png"
        if not img_path.exists():
            print(f"!! missing input image {img_path}, skipping")
            continue
        out_path = outdir / f"cosmos3_{scene}_i2v.mp4"
        print(f"\n=== {scene} -> {out_path.name} ===")
        image = load_image(str(img_path))
        result = pipe(
            prompt=prompts[scene],
            negative_prompt=args.negative_prompt,
            image=image,
            num_frames=args.num_frames,
            height=args.height,
            width=args.width,
            fps=args.fps,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            enable_sound=False,
            add_resolution_template=False,
            add_duration_template=False,
            enable_safety_check=not args.no_guardrail,
            generator=torch.Generator(device="cuda").manual_seed(args.seed),
        )
        export_to_video(result.video, str(out_path), fps=args.fps, macro_block_size=1)
        print(f"saved {out_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()

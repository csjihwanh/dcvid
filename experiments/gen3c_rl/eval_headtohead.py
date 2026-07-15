#!/usr/bin/env python3
"""Fixed-eval head-to-head for the GEN3C Flow-GRPO runs (cosmos env, 1 GPU).

Loads a LoRA checkpoint (or base), generates DETERMINISTICALLY (stock EDM-Euler ODE, no
exploration noise) on a fixed eval set using the correct 4D dynamic conditioning, and
scores BOTH HPSv3 and geometric camera-adherence. Run for A's final LoRA, B's final LoRA,
and the base model, then compare -> the clean, same-input head-to-head.

Usage:
  python eval_headtohead.py --inputs runs/inputs.json --vggt_root runs/vggt4d \
     --out_dir eval/A --lora runs/A_hps_geo/lora_iter0039.pt --reward_gpu 0 --num_steps 20
  (omit --lora for the base model)
"""
import argparse, os, sys, json, importlib.util, subprocess
import numpy as np
import torch

_DCVID = "/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid"
_RL = f"{_DCVID}/experiments/gen3c_rl"
# import the trainer module to reuse build_4d_conditioning + path/chdir setup
spec = importlib.util.spec_from_file_location("fg", f"{_RL}/flowgrpo.py")
fg = importlib.util.module_from_spec(spec); spec.loader.exec_module(fg)

from PIL import Image
from cosmos_predict1.diffusion.inference.gen3c_pipeline import Gen3cPipeline
from cosmos_predict1.diffusion.training.utils.peft.peft import add_lora_layers, setup_lora_requires_grad
from cosmos_predict1.diffusion.training.utils.peft.lora_config import get_fa_ca_qv_lora_config
from cosmos_predict1.diffusion.training.utils.layer_control.peft_control_config_parser import LayerControlConfigParser
from cosmos_predict1.utils.io import save_video


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--vggt_root", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--lora", default="")
    ap.add_argument("--lora_rank", type=int, default=8)
    ap.add_argument("--num_steps", type=int, default=20)
    ap.add_argument("--height", type=int, default=704)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--num_frames", type=int, default=121)
    ap.add_argument("--guidance", type=float, default=7.0)
    ap.add_argument("--score_frames", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--reward_gpu", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda")
    os.makedirs(args.out_dir, exist_ok=True)
    items = json.load(open(args.inputs))["items"]

    pipeline = Gen3cPipeline(
        inference_type="video2world", checkpoint_dir="checkpoints", checkpoint_name="Gen3C-Cosmos-7B",
        prompt_upsampler_dir=None, enable_prompt_upsampler=False,
        offload_network=False, offload_tokenizer=False, offload_text_encoder_model=False,
        offload_prompt_upsampler=True, offload_guardrail_models=True, disable_guardrail=True,
        disable_prompt_encoder=False, guidance=args.guidance, num_steps=args.num_steps,
        height=args.height, width=args.width, fps=24, num_video_frames=args.num_frames, seed=args.seed)
    model = pipeline.model

    parsed = LayerControlConfigParser(config=get_fa_ca_qv_lora_config(28, args.lora_rank, 1)).parse()
    add_lora_layers(model, parsed); setup_lora_requires_grad(model); model.net.cuda()
    if args.lora and os.path.exists(args.lora):
        sd = torch.load(args.lora, map_location="cuda")
        _, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[eval] loaded {len(sd)-len([k for k in sd if k in unexpected])}/{len(sd)} LoRA tensors from {args.lora}", flush=True)
    else:
        print("[eval] BASE model (no LoRA)", flush=True)
    model.eval()

    sel = [int(x) for x in np.linspace(0, args.num_frames - 1, args.score_frames)]
    samples = []
    for item in items:
        it = dict(item)  # fixed deterministic trajectory per clip (already assigned in inputs)
        warp_img, warp_msk, gw2c, gK, ref = fg.build_4d_conditioning(it, args, device, args.vggt_root)
        idir = os.path.join(args.out_dir, it["id"]); os.makedirs(idir, exist_ok=True)
        tgt = os.path.join(idir, "target_w2c.npy"); np.save(tgt, gw2c[0, sel].detach().cpu().numpy())
        pipeline.seed = args.seed
        with torch.no_grad():
            video, _ = pipeline.generate(prompt=it["prompt"], image_path=ref, negative_prompt="",
                                         rendered_warp_images=warp_img, rendered_warp_masks=warp_msk)
        mp4 = os.path.join(idir, "video.mp4")
        save_video(video=video, fps=24, H=video.shape[1], W=video.shape[2], video_save_quality=5, video_save_path=mp4)
        frames = []
        for j, s in enumerate(sel):
            fp = os.path.join(idir, f"f{j:03d}.png"); Image.fromarray(video[s]).save(fp); frames.append(os.path.abspath(fp))
        samples.append(dict(id=it["id"], frames=frames, prompt=it["prompt"], target_w2c_npy=os.path.abspath(tgt), mp4=mp4))
        print(f"[eval] generated {it['id']}", flush=True)

    del pipeline, model
    torch.cuda.empty_cache()

    # score BOTH metrics on the reward GPU
    hspec = os.path.join(args.out_dir, "hps_spec.json"); hout = os.path.join(args.out_dir, "hps.json")
    json.dump({"items": [{"id": s["id"], "frames": s["frames"], "prompt": s["prompt"]} for s in samples]}, open(hspec, "w"))
    henv = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    henv["CUDA_VISIBLE_DEVICES"] = str(args.reward_gpu); henv["HF_HOME"] = f"{_DCVID}/cosmos/hf_cache"
    subprocess.run([f"{_DCVID}/HPSv3/.venv/bin/python", f"{_RL}/score_hps.py", "--spec", hspec, "--out", hout, "--batch", "4"], check=True, env=henv)
    gspec = os.path.join(args.out_dir, "geo_spec.json"); gout = os.path.join(args.out_dir, "geo.json")
    json.dump({"items": [{"id": s["id"], "frames": s["frames"], "target_w2c": np.load(s["target_w2c_npy"]).tolist()} for s in samples]}, open(gspec, "w"))
    subprocess.run(["/NHNHOME/WORKSPACE/26moe001_D/miniconda3/envs/cosmos-predict1/bin/python", f"{_RL}/score_geo.py", "--spec", gspec, "--out", gout],
                   check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(args.reward_gpu)})

    hps = json.load(open(hout)); geo = json.load(open(gout))
    res = {s["id"]: {"hps": hps[s["id"]]["hps"], "geo": geo[s["id"]]["geo"]} for s in samples}
    res["_mean"] = {"hps": float(np.mean([res[s['id']]["hps"] for s in samples])),
                    "geo": float(np.mean([res[s['id']]["geo"] for s in samples]))}
    json.dump(res, open(os.path.join(args.out_dir, "eval_scores.json"), "w"))
    print(f"[eval] MEAN hps={res['_mean']['hps']:.3f} geo={res['_mean']['geo']:.3f} -> {args.out_dir}/eval_scores.json", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""One end-to-end 4D reshoot generation to confirm the output is DYNAMIC + camera moves."""
import sys, json, importlib.util, glob, numpy as np, torch
from PIL import Image

_DCVID = "/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid"
spec = importlib.util.spec_from_file_location("fg", f"{_DCVID}/experiments/gen3c_rl/flowgrpo.py")
fg = importlib.util.module_from_spec(spec); spec.loader.exec_module(fg)  # sets paths + chdir GEN3C
from cosmos_predict1.diffusion.inference.gen3c_pipeline import Gen3cPipeline
from cosmos_predict1.utils.io import save_video


class A: pass
a = A(); a.num_frames = 121; a.height = 704; a.width = 1280
vroot = f"{_DCVID}/experiments/gen3c_rl/runs/vggt4d"
outdir = f"{_DCVID}/experiments/gen3c_rl/_verify/gen4d"; import os; os.makedirs(outdir, exist_ok=True)
item = json.load(open(f"{_DCVID}/experiments/gen3c_rl/runs/inputs.json"))["items"][1]  # a 16:9 clip
item["trajectory"] = "clockwise"; item["movement_distance"] = 0.25
print("clip:", item["id"], "traj:", item["trajectory"], flush=True)

pipeline = Gen3cPipeline(
    inference_type="video2world", checkpoint_dir="checkpoints", checkpoint_name="Gen3C-Cosmos-7B",
    prompt_upsampler_dir=None, enable_prompt_upsampler=False,
    offload_network=False, offload_tokenizer=False, offload_text_encoder_model=False,
    offload_prompt_upsampler=True, offload_guardrail_models=True, disable_guardrail=True,
    disable_prompt_encoder=False, guidance=7.0, num_steps=20, height=704, width=1280, fps=24,
    num_video_frames=121, seed=1)

warp_img, warp_msk, gw2c, gK, ref = fg.build_4d_conditioning(item, a, torch.device("cuda"), vroot)
# save warp video
wv = (warp_img[0, :, 0].float().clamp(0, 1).permute(0, 2, 3, 1) * 255).to(torch.uint8).cpu().numpy()
save_video(video=wv, fps=24, H=wv.shape[1], W=wv.shape[2], video_save_quality=5, video_save_path=f"{outdir}/warp.mp4")

pipeline.seed = 1
with torch.no_grad():
    video, _ = pipeline.generate(prompt=item["prompt"], image_path=ref, negative_prompt="",
                                 rendered_warp_images=warp_img, rendered_warp_masks=warp_msk)
save_video(video=video, fps=24, H=video.shape[1], W=video.shape[2], video_save_quality=5, video_save_path=f"{outdir}/generated.mp4")
# copy source frames to a video for comparison
src = sorted(glob.glob(f"{vroot}/{item['id']}/frames/*.png"))
sv = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in src]).astype(np.uint8)
save_video(video=sv, fps=24, H=sv.shape[1], W=sv.shape[2], video_save_quality=5, video_save_path=f"{outdir}/source.mp4")

# motion metrics: mean abs diff between frames 30 apart (subject/camera motion present?)
def interframe(v):  # v: (T,H,W,3) uint8
    v = v.astype(np.float32) / 255.0
    return float(np.mean([np.abs(v[t] - v[t - 30]).mean() for t in range(30, len(v), 30)]))
print(f"GENERATED inter-frame(30) motion = {interframe(video):.4f}", flush=True)
print(f"SOURCE    inter-frame(30) motion = {interframe(sv):.4f}", flush=True)
print(f"saved: {outdir}/source.mp4 warp.mp4 generated.mp4", flush=True)

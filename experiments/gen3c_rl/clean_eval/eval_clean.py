"""Clean-sampler eval: same GEN3C+LoRA weights + same conditioning + same init noise,
generate twice — (a) training SDE sampler (eta=0.3, 10 steps) vs (b) clean ODE (eta=0, 35 steps).
Isolates the sampler as the only variable to test whether "noisy/blurry" is just the
exploration rollout. No grad, no reward models, no optimizer, no wandb. Memory-capped so a
co-located trainer can never be starved.
"""
import os, sys, types, json, argparse
import numpy as np
import torch

RL = "/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid/experiments/gen3c_rl"
GEN3C = "/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid/GEN3C"
sys.path.insert(0, RL)      # flowgrpo.py
sys.path.insert(0, GEN3C)   # cosmos_predict1

ap = argparse.ArgumentParser()
ap.add_argument("--clip", default="celebv_TMGcgzR4le8_0.mp4")
ap.add_argument("--run", default="E1_warp_hps")
ap.add_argument("--ckpt", default="lora_iter0039.pt")
ap.add_argument("--traj", default="clockwise")
ap.add_argument("--out", default="/tmp/claude-3196/-NHNHOME/c463385e-dbaf-48fb-bf48-36049eb818ef/scratchpad/eval_out")
ap.add_argument("--mem_frac", type=float, default=0.38)
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)

# ---- hard memory cap: overshoot OOMs THIS process, never the co-located trainer ----
torch.cuda.set_per_process_memory_fraction(A.mem_frac, 0)
def memrep(tag):
    free, total = torch.cuda.mem_get_info(0)
    used = torch.cuda.memory_reserved(0) / 1e9
    print(f"[mem] {tag}: my_reserved={used:.1f}GB  device_free={free/1e9:.1f}GB/{total/1e9:.0f}GB", flush=True)

import flowgrpo as fg
from cosmos_predict1.diffusion.inference.gen3c_pipeline import Gen3cPipeline
from cosmos_predict1.diffusion.training.utils.peft.peft import add_lora_layers, setup_lora_requires_grad, get_all_lora_params
from cosmos_predict1.diffusion.training.utils.peft.lora_config import get_fa_ca_qv_lora_config
LayerControlConfigParser = fg.LayerControlConfigParser  # exact class the trainer uses
from cosmos_predict1.utils.io import save_video

device = torch.device("cuda:0")

class Args:  # mirror the trainer's config exactly
    num_frames = 121; height = 704; width = 1280
    guidance = 7.0; num_steps = 35; seed = 1
    lora_rank = 8; logp_reduce = "mean"; eta = 0.0
    out_dir = A.out
    vggt_root = os.path.join(RL, "runs", "vggt4d")
args = Args()

# ---- build pipeline (constructed at 35 steps; we flip per-gen below) ----
print("[eval] building Gen3C pipeline ...", flush=True)
pipeline = Gen3cPipeline(
    inference_type="video2world", checkpoint_dir="checkpoints", checkpoint_name="Gen3C-Cosmos-7B",
    prompt_upsampler_dir=None, enable_prompt_upsampler=False,
    offload_network=False, offload_tokenizer=False, offload_text_encoder_model=False,
    offload_prompt_upsampler=True, offload_guardrail_models=True,
    disable_guardrail=True, disable_prompt_encoder=False,
    guidance=args.guidance, num_steps=args.num_steps,
    height=args.height, width=args.width, fps=24, num_video_frames=args.num_frames, seed=args.seed)
model = pipeline.model
memrep("after pipeline")

raw_cfg = get_fa_ca_qv_lora_config(first_nblocks=28, rank=args.lora_rank, scale=1)
parsed = LayerControlConfigParser(config=raw_cfg).parse()
add_lora_layers(model, parsed)
setup_lora_requires_grad(model)
model.net.cuda()

ckpt_path = os.path.join(RL, "runs", A.run, A.ckpt)
sd = torch.load(ckpt_path, map_location="cuda")
msd = dict(model.named_parameters()); n = 0
for k, v in sd.items():
    if k in msd:
        msd[k].data.copy_(v.to(msd[k].dtype)); n += 1
print(f"[eval] loaded {n}/{len(sd)} LoRA params from {ckpt_path}", flush=True)

model.generate_samples_from_batch = types.MethodType(fg.make_grpo_sampler(), model)
model._grpo_ctx = dict(eta=0.0, logp_reduce=args.logp_reduce, init_noise=None)
state_shape = model.state_shape

# ---- conditioning (precomputed geometry -> no VGGT/MoGe load) ----
# load the exact item (prompt/trajectory/movement_distance) the trainer used
inp = json.load(open(os.path.join(RL, "runs", "inputs.json")))
item = next((it for it in inp["items"] if it["id"] == A.clip), None)
assert item is not None, f"clip {A.clip} not in inputs.json items"

print(f"[eval] clip={A.clip} traj={item['trajectory']} prompt={item['prompt'][:60]!r}", flush=True)
warp_img, warp_msk, gw2c, gK, ref = fg.build_4d_conditioning(item, args, device, args.vggt_root)
memrep("after conditioning")

# save the warp conditioning (what the model must inpaint) for context
wv = warp_img[0, :, 0].float().clamp(0, 1)
wv = (wv.permute(0, 2, 3, 1) * 255).to(torch.uint8).cpu().numpy()
save_video(video=wv, fps=24, H=wv.shape[1], W=wv.shape[2], video_save_quality=5,
           video_save_path=os.path.join(A.out, "warp_input.mp4"))

# ---- shared init noise: identical starting point for both samplers ----
torch.manual_seed(4242)
init_noise = torch.randn(size=(1,) + tuple(state_shape), **model.tensor_kwargs) * model.scheduler.init_noise_sigma

def gen(tag, eta, num_steps):
    torch.cuda.empty_cache()
    pipeline.num_steps = num_steps                 # flip step count
    model._grpo_ctx["eta"] = eta
    model._grpo_ctx["init_noise"] = init_noise.clone()
    torch.manual_seed(4242)                        # reproducible per-step SDE noise
    with torch.no_grad():
        out = pipeline.generate(prompt=item["prompt"], image_path=ref, negative_prompt="",
                                rendered_warp_images=warp_img, rendered_warp_masks=warp_msk)
    video, _ = out
    actual = len(model._grpo_last["traj"])
    ok = "OK" if actual == num_steps else f"!! WANTED {num_steps}"
    print(f"[eval] {tag}: eta={eta} requested_steps={num_steps} actual_traj_steps={actual} [{ok}]", flush=True)
    path = os.path.join(A.out, f"{tag}.mp4")
    save_video(video=video, fps=24, H=video.shape[1], W=video.shape[2], video_save_quality=5, video_save_path=path)
    print(f"[eval] wrote {path}", flush=True)
    memrep(f"after {tag}")

gen("A_sde_eta0.3_10step", eta=0.3, num_steps=10)   # reproduce the training rollout
gen("B_clean_eta0_35step", eta=0.0, num_steps=35)   # the clean eval
print("[eval] DONE", flush=True)

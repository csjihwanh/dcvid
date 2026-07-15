"""Probe: does the recon-warmup checkpoint gain the ability to COMPLETE warped video from a
NOVEL camera trajectory (generalization beyond the round-trip recon it trains on)?
For a FIXED set of clips saves original/warped/output, builds a montage, computes a completion
metric (fraction of hole pixels left near-black in the output; LOWER = better completion), and
optionally logs montage+metric to a persistent wandb run keyed by warmup iter.
Clean deterministic sampler. No grad; memory-capped to co-locate with training.
"""
import os, sys, types, json, argparse
import numpy as np, torch, cv2

RL = "/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid/experiments/gen3c_rl"
GEN3C = "/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid/GEN3C"
sys.path.insert(0, RL); sys.path.insert(0, GEN3C)

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--iter", type=int, default=-1, help="warmup iter of this ckpt (wandb x-axis)")
ap.add_argument("--n", type=int, default=10)
ap.add_argument("--steps", type=int, default=30)
ap.add_argument("--out", required=True)
ap.add_argument("--mem_frac", type=float, default=0.35)
ap.add_argument("--wandb", type=int, default=0)
ap.add_argument("--guidance", type=float, default=7.0, help="CFG scale; 1.0 = no CFG (recon-like)")
ap.add_argument("--text", default="prompt", choices=["prompt", "zero"],
                help="'zero' = zero T5 embeddings, matching what recon_step trains with")
ap.add_argument("--tag", default="", help="wandb key prefix for ablation arms")
ap.add_argument("--wandb_run", default="vw_reshoot_probe")
ap.add_argument("--wandb_name", default="VW_reshoot_probe")
ap.add_argument("--clip_ids", default="", help="comma list of item indices (default: first --n)")
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)
torch.cuda.set_per_process_memory_fraction(A.mem_frac, 0)

import flowgrpo as fg
from cosmos_predict1.diffusion.inference.gen3c_pipeline import Gen3cPipeline
from cosmos_predict1.diffusion.training.utils.peft.peft import add_lora_layers, setup_lora_requires_grad
from cosmos_predict1.diffusion.training.utils.peft.lora_config import get_fa_ca_qv_lora_config
from cosmos_predict1.utils.io import save_video
LayerControlConfigParser = fg.LayerControlConfigParser
device = torch.device("cuda:0")

class Args:
    num_frames = 121; height = 704; width = 1280; guidance = A.guidance; num_steps = A.steps
    seed = 1; lora_rank = 8; logp_reduce = "mean"; eta = 0.0
    out_dir = A.out; vggt_root = f"{RL}/runs/vggt4d"; checkpoint_name = "Cosmos-Predict1-7B-Video2World-vanilla"
args = Args()

from cosmos_predict1.diffusion.inference.world_generation_pipeline import MODEL_NAME_DICT
MODEL_NAME_DICT.setdefault(args.checkpoint_name, "GEN3C_Cosmos_7B")
pipeline = Gen3cPipeline(
    inference_type="video2world", checkpoint_dir="checkpoints", checkpoint_name=args.checkpoint_name,
    prompt_upsampler_dir=None, enable_prompt_upsampler=False,
    offload_network=False, offload_tokenizer=False, offload_text_encoder_model=False,
    offload_prompt_upsampler=True, offload_guardrail_models=True, disable_guardrail=True,
    disable_prompt_encoder=False, guidance=args.guidance, num_steps=args.num_steps,
    height=args.height, width=args.width, fps=24, num_video_frames=args.num_frames, seed=args.seed)
model = pipeline.model
add_lora_layers(model, LayerControlConfigParser(config=get_fa_ca_qv_lora_config(first_nblocks=28, rank=args.lora_rank, scale=1)).parse())
setup_lora_requires_grad(model); model.net.cuda()
sd = torch.load(A.ckpt, map_location="cuda"); msd = dict(model.named_parameters()); n = 0
for k, v in sd.items():
    if k in msd: msd[k].data.copy_(v.to(msd[k].dtype)); n += 1
print(f"[probe] loaded {n}/{len(sd)} params from {A.ckpt}", flush=True)
model.generate_samples_from_batch = types.MethodType(fg.make_grpo_sampler(), model)
model._grpo_ctx = dict(eta=0.0, logp_reduce=args.logp_reduce, init_noise=None)
state_shape = model.state_shape

# ---- ablation knobs: make the reshoot conditioning match recon_step's ----
pipeline.guidance = A.guidance          # sampler reads self.guidance (1.0 => no CFG)
if A.text == "zero":
    # recon_step trains with t5_text_embeddings = zeros; force the same here.
    _orig_te = pipeline._run_text_embedding_on_prompt_with_offload
    def _zero_text(prompts, **kw):
        n = len(prompts) if isinstance(prompts, (list, tuple)) else 1
        z = [torch.zeros(512, 1024, device=device, dtype=model.tensor_kwargs["dtype"]) for _ in range(n)]
        return z, None
    pipeline._run_text_embedding_on_prompt_with_offload = _zero_text
print(f"[probe] ARM tag={A.tag or '(none)'} guidance={A.guidance} text={A.text} steps={A.steps}", flush=True)

_all = json.load(open(f"{RL}/runs/inputs.json"))["items"]
items = ([_all[int(i)] for i in A.clip_ids.split(",")] if A.clip_ids else _all[:A.n])
def midframe(arr):  # (T,H,W,3) uint8 -> resized mid frame
    return cv2.resize(arr[len(arr) // 2], (320, 180))
tiles, fill_scores = [], []
for i, item in enumerate(items):
    cid = item["id"]; tag = f"{i:02d}_{cid.split('.')[0][:24]}"
    try:
        image, dep, w2c, K = fg.clip_geometry(cid, args, device, args.vggt_root)
        orig = (image.permute(0, 2, 3, 1).clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
        warp_img, warp_msk, gw2c, gK, ref = fg.build_4d_conditioning(item, args, device, args.vggt_root)
        wv = (warp_img[0, :, 0].float().clamp(0, 1).permute(0, 2, 3, 1) * 255).to(torch.uint8).cpu().numpy()
        torch.manual_seed(1000 + i)
        model._grpo_ctx["init_noise"] = torch.randn((1,) + tuple(state_shape), **model.tensor_kwargs) * model.scheduler.init_noise_sigma
        model._grpo_ctx["eta"] = 0.0; pipeline.num_steps = A.steps
        with torch.no_grad():
            out, _ = pipeline.generate(prompt=item["prompt"], image_path=ref, negative_prompt="",
                                       rendered_warp_images=warp_img, rendered_warp_masks=warp_msk)
        # completion metric: near-black fraction inside INTERIOR disocclusion holes only.
        # The warp mask's holes are dominated by out-of-frame border regions (camera rotates
        # frame edges out of frustum) which the model rightly leaves black -> border-connected
        # holes are flood-filled out; we score only holes surrounded by valid content.
        from scipy import ndimage
        msk_np = (warp_msk[0, :, 0, 0].cpu().numpy() > 0.5)   # (T,H,W) valid
        out_np = out.astype(np.float32) / 255.0
        sfr = np.linspace(0, len(out_np) - 1, 8).astype(int)
        fds = []
        for t in sfr:
            hole = ~msk_np[t]
            lab, nlab = ndimage.label(hole)                  # connected hole components
            border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
            interior = hole & ~np.isin(lab, list(border))    # holes NOT touching the frame edge
            if interior.sum() < 200:                          # too few interior hole px this frame
                continue
            luma = out_np[t].mean(axis=2)
            fds.append(float((luma[interior] < 0.08).mean()))
        fd = float(np.mean(fds)) if fds else float("nan")
        fill_scores.append(fd)
        for nm, arr in [("original", orig), ("warped", wv), ("output", out)]:
            save_video(video=arr, fps=24, H=arr.shape[1], W=arr.shape[2], video_save_quality=5,
                       video_save_path=os.path.join(A.out, f"{tag}_{nm}.mp4"))
        strip = np.hstack([midframe(orig), np.full((180, 2, 3), 40, np.uint8), midframe(wv),
                           np.full((180, 2, 3), 40, np.uint8), midframe(out)])
        lab = np.zeros((14, strip.shape[1], 3), np.uint8)
        cv2.putText(lab, f"{tag} fill_dark={fd:.3f}", (4, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 220, 255), 1, cv2.LINE_AA)
        tiles.append(np.vstack([lab, strip]))
        print(f"[probe]   {tag} fill_dark={fd:.3f}", flush=True)
        del warp_img, warp_msk, image; torch.cuda.empty_cache()
    except Exception as e:
        print(f"[probe]   FAILED {cid}: {type(e).__name__}: {e}", flush=True)

hdr = np.zeros((24, tiles[0].shape[1], 3), np.uint8)
for j, t in enumerate(["ORIGINAL", "WARPED (novel traj)", "OUTPUT"]):
    cv2.putText(hdr, t, (j * 322 + 4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
montage = np.vstack([hdr] + tiles)
mpath = os.path.join(A.out, f"montage_iter{A.iter:05d}{('_' + A.tag) if A.tag else ''}.png")
cv2.imwrite(mpath, cv2.cvtColor(montage, cv2.COLOR_RGB2BGR))
fill_mean = float(np.nanmean(fill_scores)) if fill_scores else float("nan")
print(f"[probe] DONE iter={A.iter} mean_fill_dark={fill_mean:.4f} montage={mpath}", flush=True)

if A.wandb:
    import wandb
    wandb.init(project="gen3c-flowgrpo", entity="snu_csjihwanh", id=A.wandb_run,
               name=A.wandb_name, resume="allow")
    pre = f"reshoot/{A.tag}" if A.tag else "reshoot"
    wandb.log({f"{pre}/mean_fill_dark": fill_mean,
               f"{pre}/montage": wandb.Image(mpath, caption=f"iter{A.iter} {A.tag} g={A.guidance} text={A.text}"),
               f"{pre}/guidance": A.guidance}, step=A.iter)
    wandb.finish()
    print(f"[probe] logged to wandb run {A.wandb_name} (prefix {pre})", flush=True)

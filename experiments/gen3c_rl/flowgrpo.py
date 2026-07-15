#!/usr/bin/env python3
"""Flow-GRPO (online RL) for GEN3C. Runs in the cosmos-predict1 conda env.

Policy = Gen3C-Cosmos-7B + LoRA (only LoRA trains). We convert GEN3C's deterministic
EDM-Euler ODE sampler into a stochastic SDE policy: each denoising step is a Gaussian
pi_theta(x_{t-1}|x_t) = N(mu_theta(x_t), std_t^2 I) over the *generation region*. We
sample a GROUP of G videos per prompt, score them with HPSv3 (+ optional geometric
camera-adherence via VGGT), form group-relative advantages, and do a PPO-clipped
policy-gradient update on the LoRA params.

Reuses the inference pipeline's proven conditioning (MoGe -> Cache3D warp -> _get_conditions
-> T5 text) by monkey-patching only model.generate_samples_from_batch.

This file is the trainer core. Reward scoring is delegated to the standalone scorers
score_hps.py (HPSv3 venv) and score_geo.py (this env), invoked as subprocesses.
"""
import argparse, os, sys, json, math, subprocess, time, glob, shutil
import numpy as np
import cv2
import torch
import imageio.v3 as iio

_DCVID = "/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid"
_GEN3C = f"{_DCVID}/GEN3C"
_RL = f"{_DCVID}/experiments/gen3c_rl"
sys.path.insert(0, _GEN3C)
os.chdir(_GEN3C)

from PIL import Image
from moge.model.v1 import MoGeModel
from cosmos_predict1.diffusion.inference.gen3c_pipeline import Gen3cPipeline
from cosmos_predict1.diffusion.inference.cache_3d import Cache3D_Buffer, Cache4D
from cosmos_predict1.diffusion.inference.camera_utils import generate_camera_trajectory
from cosmos_predict1.diffusion.inference.forward_warp_utils_pytorch import double_forward_warp
from cosmos_predict1.utils.io import save_video

_RT_TRAJ = ["clockwise", "counterclockwise", "left", "right", "up", "down"]


def make_recon_batch(clip_id, args, device, vggt_root, rng):
    """On-the-fly round-trip recon example for any clip: warp original -> random detour pose
    -> back to original camera, giving a holed original-camera video + mask + the GT original.
    Returns (orig_pix (1,3,T,H,W)[-1,1], cond_state (1,T,1,3,H,W)[0,1], cond_mask (1,T,1,1,H,W))."""
    F, H, W = args.num_frames, args.height, args.width
    image, dep, w2c, K = clip_geometry(clip_id, args, device, vggt_root)  # (F,3,H,W)[0,1], (F,H,W), ...
    dep_t = torch.from_numpy(dep).unsqueeze(1).to(device).float()
    K_t = torch.from_numpy(K).to(device).float()
    identity = torch.eye(4, device=device)
    traj = _RT_TRAJ[rng.randint(len(_RT_TRAJ))]
    center_depth = float(np.clip(np.median(dep), 0.5, 50.0))

    def _warp_at(dist):
        detour, _ = generate_camera_trajectory(trajectory_type=traj, initial_w2c=identity,
            initial_intrinsics=K_t[0], num_frames=F, movement_distance=dist,
            camera_rotation="center_facing", center_depth=center_depth, device="cuda")
        detour = detour[0].float()
        rt, mk = [], []
        for s in range(0, F, 16):
            e = min(s + 16, F)
            tw, twm, _, _ = double_forward_warp(image[s:e], torch.ones(e - s, 1, H, W, device=device),
                                                dep_t[s:e], K_t[s:e], detour[s:e])
            rt.append(tw); mk.append(twm)
        return torch.cat(rt), torch.cat(mk)

    # target hole ratio ~ U(5%,40%): probe-warp at a reference distance, then scale the detour
    # distance by target/measured (disocclusion area grows ~linearly with parallax) and re-warp.
    target_holes = float(rng.uniform(0.05, 0.40))
    rt, mk = _warp_at(0.08)
    h0 = float(1.0 - mk.clamp(0, 1).mean())
    dist = float(np.clip(0.08 * target_holes / max(h0, 1e-3), 0.02, 0.5))
    rt, mk = _warp_at(dist)
    hole_frac = float(1.0 - mk.clamp(0, 1).mean())

    orig_pix = (image * 2 - 1).permute(1, 0, 2, 3).unsqueeze(0)                       # (1,3,T,H,W) [-1,1]
    cond_state = rt.clamp(0, 1).unsqueeze(0).unsqueeze(2)                              # (1,T,1,3,H,W)
    cond_mask = mk.clamp(0, 1).unsqueeze(0).unsqueeze(2)                               # (1,T,1,1,H,W)
    return orig_pix, cond_state, cond_mask, hole_frac
from cosmos_predict1.diffusion.training.utils.peft.peft import add_lora_layers, setup_lora_requires_grad, get_all_lora_params
from cosmos_predict1.diffusion.training.utils.peft.lora_config import get_fa_ca_qv_lora_config
from cosmos_predict1.diffusion.training.utils.layer_control.peft_control_config_parser import LayerControlConfigParser

HPS_PY = f"{_DCVID}/HPSv3/.venv/bin/python"
COSMOS_PY = "/NHNHOME/WORKSPACE/26moe001_D/miniconda3/envs/cosmos-predict1/bin/python"
OPENVID = "/NHNHOME/datasets/openvid/videos"
sys.path.insert(0, f"{_DCVID}/vggt-omega")

_VGGT = {"model": None}


def get_vggt():
    """Lazily load VGGT-Omega once (for on-the-fly geometry over the full clip pool)."""
    if _VGGT["model"] is None:
        from vggt_omega.models import VGGTOmega
        m = VGGTOmega().eval()
        m.load_state_dict(torch.load(f"{_DCVID}/vggt-omega/checkpoints/vggt_omega_1b_512.pt", map_location="cpu"))
        _VGGT["model"] = m.to("cuda")
    return _VGGT["model"]


def clip_geometry(clip_id, args, device, vggt_root=""):
    """Return (image (F,3,H,W)[0,1], depth_HW (F,H,W), w2c (F,4,4), K (F,3,3)) for a clip.
    Uses precomputed vggt_root/<clip>/geom.npz if present, else computes VGGT geometry
    on-the-fly from the source OpenVid mp4 (no storage; supports the full 10k pool)."""
    import tempfile
    import run_video
    F, H, W = args.num_frames, args.height, args.width
    pre = os.path.join(vggt_root, clip_id, "geom.npz") if vggt_root else ""
    if pre and os.path.exists(pre):
        g = np.load(pre)
        depth = g["depth"].astype(np.float32)[..., 0]; extr = g["extrinsic"].astype(np.float32); intr = g["intrinsic"].astype(np.float32)
        fpaths = sorted(glob.glob(os.path.join(vggt_root, clip_id, "frames", "*.png")))[:F]
        imgs = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in fpaths]).astype(np.float32) / 255.0
    else:
        vid = iio.imread(os.path.join(OPENVID, clip_id), plugin="pyav")
        sel = [int(x) for x in np.linspace(0, len(vid) - 1, F)]
        td = tempfile.mkdtemp(dir=args.out_dir); fpaths = []
        imgs = np.empty((F, H, W, 3), np.float32)
        for i, s in enumerate(sel):
            im = Image.fromarray(vid[s]).resize((W, H), Image.BILINEAR)
            imgs[i] = np.asarray(im).astype(np.float32) / 255.0
            p = os.path.join(td, f"f{i:03d}.png"); im.save(p); fpaths.append(p)
        with torch.no_grad():
            pred = run_video.run_model(fpaths, get_vggt(), 512)
        shutil.rmtree(td, ignore_errors=True)
        depth = np.asarray(pred["depth"]).astype(np.float32)[..., 0]; extr = np.asarray(pred["extrinsic"]).astype(np.float32); intr = np.asarray(pred["intrinsic"]).astype(np.float32)
    fh, fw = depth.shape[1], depth.shape[2]
    dep = np.stack([cv2.resize(depth[i], (W, H), interpolation=cv2.INTER_NEAREST) for i in range(F)])
    K = intr.copy(); K[:, 0] *= (W / float(fw)); K[:, 1] *= (H / float(fh))
    w2c = np.tile(np.eye(4, dtype=np.float32), (F, 1, 1)); w2c[:, :3, :4] = extr
    image = torch.from_numpy(imgs).permute(0, 3, 1, 2).to(device)
    return image, dep, w2c, K


# ------------------------- SDE policy sampler (monkey-patched) -------------------------

def make_grpo_sampler():
    """Returns a bound-method replacement for DiffusionV2WModel.generate_samples_from_batch
    that runs an SDE policy, logging per-step (x_t, x_{t-1}, sigma, logprob_old, gen_mask).
    Reads self._grpo_ctx for {init_noise, eta, logp_reduce}; writes self._grpo_last."""

    def _sample(self, data_batch, guidance=7.0, seed=1, state_shape=None, n_sample=1,
                is_negative_prompt=False, num_steps=10, condition_latent=None,
                num_condition_t=None, condition_augment_sigma=None,
                add_input_frames_guidance=False):
        ctx = self._grpo_ctx
        sigma_data = self.scheduler.config.sigma_data
        condition, uncondition = self._get_conditions(
            data_batch, is_negative_prompt, condition_latent, num_condition_t, add_input_frames_guidance)
        self.scheduler.set_timesteps(num_steps)

        xt = ctx["init_noise"].to(**self.tensor_kwargs)
        timesteps = list(self.scheduler.timesteps)
        traj = []
        for i, t in enumerate(timesteps):
            self.scheduler._init_step_index(t)
            si = self.scheduler.step_index
            sigma = self.scheduler.sigmas[si].to(**self.tensor_kwargs)
            sigma_next = self.scheduler.sigmas[si + 1].to(**self.tensor_kwargs)
            xt = xt.to(**self.tensor_kwargs)
            new_xt, latent, indicator = self._augment_noise_with_latent(
                xt, sigma, condition, condition_augment_sigma=condition_augment_sigma, seed=seed)
            new_xt = new_xt.to(**self.tensor_kwargs)
            new_xt_scaled = self.scheduler.scale_model_input(new_xt, timestep=t)
            tt = t.to(**self.tensor_kwargs)
            with torch.no_grad():
                noc = self.net(x=new_xt_scaled, timesteps=tt, **condition.to_dict())
                nou = self.net(x=new_xt_scaled, timesteps=tt, **uncondition.to_dict())
            net_output = noc + guidance * (noc - nou)
            latent_unscaled = self._reverse_precondition_output(latent, xt=new_xt, sigma=sigma)
            new_output = indicator * latent_unscaled + (1 - indicator) * net_output

            # deterministic EDM-Euler mean (== scheduler.step when std=0)
            c_skip = sigma_data ** 2 / (sigma ** 2 + sigma_data ** 2)
            c_out = sigma * sigma_data / (sigma ** 2 + sigma_data ** 2) ** 0.5
            x0_pred = c_skip * new_xt + c_out * new_output
            mean = new_xt + (new_xt - x0_pred) / sigma * (sigma_next - sigma)

            gen_mask = (1 - indicator)  # (B,1,T,1,1); 1 on generation region
            last = (i == len(timesteps) - 1)
            var = torch.clamp(sigma ** 2 - sigma_next ** 2, min=0.0)
            std = float(ctx["eta"]) * torch.sqrt(var)
            if last or float(std) <= 0:
                xt_next = mean
                logp = None
            else:
                eps = torch.randn_like(mean)
                xt_next = mean + std * eps * gen_mask
                logp = _gauss_logp(xt_next, mean, std, gen_mask, ctx["logp_reduce"])
            traj.append(dict(new_xt=new_xt.detach().to("cpu"), xt_next=xt_next.detach().to("cpu"),
                             sigma=float(sigma), sigma_next=float(sigma_next),
                             indicator=indicator.detach().to("cpu"),
                             logp_old=(None if logp is None else float(logp.detach()))))
            xt = xt_next

        self._grpo_last = dict(traj=traj, guidance=guidance, num_condition_t=num_condition_t,
                               condition_augment_sigma=condition_augment_sigma,
                               num_steps=num_steps, state_shape=state_shape,
                               data_batch_keys=list(data_batch.keys()))
        # stash conditions for the grad replay (constants; no grad)
        self._grpo_cond = (condition, uncondition)
        return xt

    return _sample


def _gauss_logp(x, mean, std, gen_mask, reduce="mean"):
    """Gaussian log-prob over generation-region elements. std is scalar tensor."""
    var = std ** 2
    resid2 = (x - mean) ** 2
    logp_elem = -0.5 * (resid2 / var + torch.log(2 * math.pi * var))
    m = gen_mask.expand_as(logp_elem)
    tot = (logp_elem * m).sum()
    if reduce == "mean":
        return tot / m.sum().clamp(min=1)
    return tot  # sum


# ------------------------- 4D dynamic conditioning (Cache4D) -------------------------

def build_4d_conditioning(item, args, device, vggt_root):
    """Build a DYNAMIC warp condition: Cache4D from the clip's per-frame VGGT geometry,
    rendered along a synthetic camera trajectory. Target frame t warps from source frame t
    (start_frame_idx=0), so the scene stays in motion (fixes the frozen single-frame bug).
    Returns (warp_img, warp_msk, target_w2cs, target_K, image_path)."""
    iid = item["id"]
    F, H, W = args.num_frames, args.height, args.width
    image, dep, w2c, K = clip_geometry(iid, args, device, vggt_root)  # precompute or on-the-fly VGGT
    depth_t = torch.from_numpy(dep).unsqueeze(1).to(device)        # (F,1,H,W)
    mask = torch.ones_like(depth_t)
    w2c_t = torch.from_numpy(w2c).to(device)                       # (F,4,4)
    K_t = torch.from_numpy(K).to(device)                           # (F,3,3)

    cache = Cache4D(input_image=image, input_depth=depth_t, input_mask=mask,
                    input_w2c=w2c_t, input_intrinsics=K_t, filter_points_threshold=0.05,
                    input_format=["F", "C", "H", "W"], foreground_masking=False)
    # scene-scaled camera motion so the move is visible regardless of VGGT depth scale
    center_depth = float(np.clip(np.median(dep), 0.5, 50.0))
    gw2c, gK = generate_camera_trajectory(
        trajectory_type=item.get("trajectory", "clockwise"), initial_w2c=w2c_t[0], initial_intrinsics=K_t[0],
        num_frames=F, movement_distance=float(item.get("movement_distance", 0.25)),
        camera_rotation=item.get("camera_rotation", "center_facing"), center_depth=center_depth, device=device.type)
    warp_img, warp_msk = cache.render_cache(gw2c[:, :F], gK[:, :F], start_frame_idx=0)
    ref = (image[0:1].unsqueeze(2) * 2 - 1)  # (1,3,1,H,W) in [-1,1] reference frame for the pipeline
    return warp_img, warp_msk, gw2c, gK, ref


# ------------------------- supervised recon step (round-trip masked -> original) -------------------------

def load_recon_batch(recon_root, clip, num_frames, device):
    """Load one round-trip example: original (GT), roundtrip_holed warp, mask -> tensors.
    Returns original_pix (1,3,T,H,W) in [-1,1], cond_state (1,T,1,3,H,W) [0,1],
    cond_mask (1,T,1,1,H,W) [0,1]."""
    cdir = os.path.join(recon_root, clip)
    orig = iio.imread(os.path.join(cdir, "original.mp4"), plugin="pyav")[:num_frames]        # (T,H,W,3) uint8
    warp = iio.imread(os.path.join(cdir, "roundtrip_holed.mp4"), plugin="pyav")[:num_frames]
    mask = iio.imread(os.path.join(cdir, "mask.mp4"), plugin="pyav")[:num_frames]            # (T,H,W,3) uint8 (white=valid)
    T = min(len(orig), len(warp), len(mask))
    o = torch.from_numpy(orig[:T]).float().permute(3, 0, 1, 2).unsqueeze(0) / 127.5 - 1.0     # (1,3,T,H,W) [-1,1]
    w = torch.from_numpy(warp[:T]).float().permute(0, 3, 1, 2).unsqueeze(0).unsqueeze(2) / 255.0  # (1,T,1,3,H,W) [0,1]
    m = torch.from_numpy(mask[:T, :, :, :1]).float().permute(0, 3, 1, 2).unsqueeze(0).unsqueeze(2) / 255.0  # (1,T,1,1,H,W)
    return o.to(device), w.to(device), m.to(device)


def recon_step(model, orig_pix, cond_state, cond_mask, args, sigma_data, num_condition_t=1,
               return_pred=False):
    """One supervised EDM reconstruction step: condition on the round-trip masked warp,
    denoise the noised GT latent, MSE(x0_pred, x0) over the generation region. Returns loss;
    with return_pred also (x0_pred latent detached, sigma float) for visualization. return_pred
    adds no collectives, so it is safe to enable on a subset of ranks."""
    dev = model.tensor_kwargs["device"]; dt = model.tensor_kwargs["dtype"]
    with torch.no_grad():
        x0 = model.encode(orig_pix.to(dt)).contiguous()  # (1,16,T',H',W') incl. *sigma_data
    Tp = x0.shape[2]
    db = {
        "t5_text_embeddings": torch.zeros(1, 512, 1024, device=dev, dtype=dt),
        "t5_text_mask": torch.ones(1, 512, device=dev, dtype=torch.int64),
        "condition_state": cond_state.to(dt), "condition_state_mask": cond_mask.to(dt),
        "fps": torch.tensor([24.0], device=dev), "num_frames": torch.tensor([args.num_frames], device=dev),
        "image_size": torch.tensor([[args.height, args.width, args.height, args.width]], device=dev, dtype=torch.float32),
        "padding_mask": torch.zeros(1, 1, args.height, args.width, device=dev),
    }
    condition, _ = model._get_conditions(db, is_negative_prompt=False, condition_latent=x0, num_condition_t=num_condition_t)
    # ensure every float condition tensor matches the net dtype (some masks are created fp32)
    for _k, _v in list(condition.to_dict().items()):
        if isinstance(_v, torch.Tensor) and _v.is_floating_point() and _v.dtype != dt:
            setattr(condition, _k, _v.to(dt))

    # EDM: sample sigma (lognormal), noise the GT latent, pin the conditioning region.
    sig_min, sig_max = float(model.scheduler.config.sigma_min), float(model.scheduler.config.sigma_max)
    sigma = torch.exp(torch.randn(1, device=dev, dtype=dt) * args.recon_sigma_std
                      + args.recon_sigma_mean).clamp(sig_min, sig_max)
    eps = torch.randn_like(x0)
    xt = x0 + sigma.view(-1, 1, 1, 1, 1) * eps
    new_xt, latent, indicator = model._augment_noise_with_latent(
        xt, sigma, condition, condition_augment_sigma=0.001, seed=1)
    new_xt = new_xt.to(dt)  # _augment_noise_with_latent upcasts via the scheduler; net is bf16
    c_in = 1.0 / (sigma ** 2 + sigma_data ** 2) ** 0.5
    c_out = sigma * sigma_data / (sigma ** 2 + sigma_data ** 2) ** 0.5
    c_skip = sigma_data ** 2 / (sigma ** 2 + sigma_data ** 2)
    c_noise = (0.25 * torch.log(sigma)).to(dt)
    net_out = model.net(x=(new_xt * c_in.view(-1, 1, 1, 1, 1)).to(dt), timesteps=c_noise, **condition.to_dict())
    x0_pred = c_skip.view(-1, 1, 1, 1, 1) * new_xt + c_out.view(-1, 1, 1, 1, 1) * net_out
    gen = (1 - indicator)  # (1,1,T',1,1): supervise only the generation region (not the known frame)
    w_sigma = (sigma ** 2 + sigma_data ** 2) / (sigma * sigma_data) ** 2
    mse = ((x0_pred - x0) ** 2 * gen).sum() / gen.expand_as(x0).sum().clamp(min=1)
    loss = args.recon_weight * w_sigma.view(()) * mse
    if return_pred:
        # Viz = the EXACT training prediction: x0_pred from the loss computation above, at the
        # training step's random sigma (no separate visualization pass). Interpretation depends
        # on sigma (in the caption): low sigma -> c_skip passes the noised GT through; high
        # sigma -> mostly model output.
        # no-warp counterfactual: SAME noised input/sigma, warp-pose channels zeroed. warp_effect
        # is measured on the raw net outputs (sigma-robust; c_skip passthrough cancels).
        with torch.no_grad():
            _pose = condition.condition_video_pose
            condition.condition_video_pose = torch.zeros_like(_pose)
            net_nw = model.net(x=(new_xt * c_in.view(-1, 1, 1, 1, 1)).to(dt),
                               timesteps=c_noise, **condition.to_dict())
            condition.condition_video_pose = _pose
            x0_pred_nw = c_skip.view(-1, 1, 1, 1, 1) * new_xt + c_out.view(-1, 1, 1, 1, 1) * net_nw
            warp_effect = float((net_out.detach() - net_nw).norm() /
                                net_out.detach().norm().clamp(min=1e-6))
            # additional probe: one-step x0-pred from PURE NOISE (sigma=80, c_skip~4e-5) ->
            # ~100% model output driven only by the conditioning. Complements the training-sigma
            # pred above (which at low sigma is mostly GT passthrough by construction).
            sv = torch.full((1,), 80.0, device=dev, dtype=dt)
            xtv = x0 + sv.view(-1, 1, 1, 1, 1) * torch.randn_like(x0)
            new_xtv, _, _ = model._augment_noise_with_latent(
                xtv, sv, condition, condition_augment_sigma=0.001, seed=1)
            new_xtv = new_xtv.to(dt)
            c_inv = 1.0 / (sv ** 2 + sigma_data ** 2) ** 0.5
            c_outv = sv * sigma_data / (sv ** 2 + sigma_data ** 2) ** 0.5
            c_skipv = sigma_data ** 2 / (sv ** 2 + sigma_data ** 2)
            c_noisev = (0.25 * torch.log(sv)).to(dt)
            net80 = model.net(x=(new_xtv * c_inv.view(-1, 1, 1, 1, 1)).to(dt),
                              timesteps=c_noisev, **condition.to_dict())
            x0_pred_s80 = c_skipv.view(-1, 1, 1, 1, 1) * new_xtv + c_outv.view(-1, 1, 1, 1, 1) * net80
        return loss, x0_pred.detach(), x0_pred_nw.detach(), x0_pred_s80.detach(), float(sigma), warp_effect
    return loss


# ------------------------- reward scoring via subprocess -------------------------

def score_group(round_dir, samples, with_geo, lambda_geo, reward_gpu):
    """samples: list of dicts with sample_id, frames, prompt, target_w2c_npy. Returns (hps, geo).
    Reward models run on `reward_gpu` (physical index) so they don't contend with the 7B policy."""
    # Clean env for the scorer subprocesses (drop cosmos PYTHONPATH; pin reward GPU).
    # CRITICAL under torchrun: strip ALL torch-distributed vars, else HF/accelerate inside the
    # scorer initializes a process group against the PARENT's rendezvous (RANK/MASTER_PORT are
    # inherited), poisoning the trainer's NCCL store -> watchdog hang -> SIGABRT (attempt-3 bug).
    _DIST_VARS = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "GROUP_RANK",
                  "ROLE_RANK", "ROLE_NAME", "ROLE_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
                  "TORCHELASTIC_", "TORCH_NCCL_", "NCCL_COMM_ID")
    def _scrub(env):
        return {k: v for k, v in env.items() if not any(k == d or k.startswith(d) for d in _DIST_VARS)}
    hps_env = _scrub({k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    hps_env["CUDA_VISIBLE_DEVICES"] = str(reward_gpu)
    hps_env["HF_HOME"] = f"{_DCVID}/cosmos/hf_cache"
    geo_env = _scrub(dict(os.environ)); geo_env["CUDA_VISIBLE_DEVICES"] = str(reward_gpu)

    spec_h = {"items": [{"id": s["sample_id"], "frames": s["frames"], "prompt": s["prompt"]} for s in samples]}
    hspec = os.path.join(round_dir, "hps_spec.json"); hout = os.path.join(round_dir, "hps.json")
    json.dump(spec_h, open(hspec, "w"))
    # batch 2 (not 4): Qwen2-VL peaks >130GB transient at batch 4 with 8x 704x1280 frames --
    # co-located with the trainer that intermittently OOMs (killed stage-2 at iter ~29).
    try:
        subprocess.run([HPS_PY, f"{_RL}/score_hps.py", "--spec", hspec, "--out", hout, "--batch", "2"],
                       check=True, env=hps_env)
    except subprocess.CalledProcessError:
        print("[score] HPS batch 2 failed; retrying batch 1", flush=True)
        subprocess.run([HPS_PY, f"{_RL}/score_hps.py", "--spec", hspec, "--out", hout, "--batch", "1"],
                       check=True, env=hps_env)
    hps = json.load(open(hout))
    geo = {}
    if with_geo:
        gitems = []
        for s in samples:
            tgt = np.load(s["target_w2c_npy"]).tolist()
            gitems.append({"id": s["sample_id"], "frames": s["frames"], "target_w2c": tgt})
        gspec = os.path.join(round_dir, "geo_spec.json"); gout = os.path.join(round_dir, "geo.json")
        json.dump({"items": gitems}, open(gspec, "w"))
        subprocess.run([COSMOS_PY, f"{_RL}/score_geo.py", "--spec", gspec, "--out", gout],
                       check=True, env=geo_env)
        geo = json.load(open(gout))
    return hps, geo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True, help="inputs spec json (items: image_path,prompt,trajectory,...)")
    ap.add_argument("--clip_index", default="", help="openvid_index.json (10k clips); if set, sample the FULL pool with on-the-fly VGGT geometry instead of --inputs")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--with_geo", type=int, default=1)
    ap.add_argument("--with_fid", type=int, default=1,
                    help="warp-fidelity reward: masked L1 between the generated video and the "
                         "warp conditioning over VALID (non-hole) pixels — anchors the reshoot "
                         "to the warped input (content faithfulness).")
    ap.add_argument("--lambda_fid", type=float, default=2.0, help="weight of z(R_fid) in the advantage")
    ap.add_argument("--lambda_fill", type=float, default=2.0,
                    help="weight of the hole-fill reward (negative near-black fraction inside "
                         "warp holes): punishes copying the warp's voids instead of inpainting.")
    ap.add_argument("--fid_gate", type=float, default=0.30,
                    help="skip the RL update when the group's BEST masked-L1 is worse than this "
                         "(all-garbage group -> no 'least-bad' gradient). 0 = off.")
    ap.add_argument("--lambda_geo", type=float, default=1.0)
    ap.add_argument("--group_size", type=int, default=6)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--prompts_per_iter", type=int, default=1)
    ap.add_argument("--num_steps", type=int, default=10)
    ap.add_argument("--height", type=int, default=704)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--guidance", type=float, default=7.0)
    ap.add_argument("--eta", type=float, default=0.6, help="SDE exploration noise scale")
    ap.add_argument("--grad_steps", type=int, default=4, help="denoising steps backprop'd per update")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--lora_rank", type=int, default=8)
    ap.add_argument("--score_frames", type=int, default=8)
    ap.add_argument("--num_frames", type=int, default=121)
    ap.add_argument("--save_every", type=int, default=10)
    ap.add_argument("--logp_reduce", default="mean")
    ap.add_argument("--reward_gpu", type=int, default=1,
                    help="physical GPU index for HPS+VGGT reward models (separate from the policy GPU)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu_ids", default="", help="comma physical GPU ids this experiment owns (reward co-location)")
    ap.add_argument("--run_name", default="", help="wandb run name (default = out_dir basename)")
    ap.add_argument("--wandb_project", default="gen3c-flowgrpo")
    ap.add_argument("--wandb_entity", default="snu_csjihwanh")
    ap.add_argument("--video_every", type=int, default=5, help="upload sample videos to wandb every N iters (0=off)")
    ap.add_argument("--vggt_root", default="", help="dir with per-clip 4D geometry (frames/ + geom.npz)")
    ap.add_argument("--recon_frac", type=float, default=0.0,
                    help="fraction of iterations that do supervised recon (round-trip masked -> original) instead of GRPO")
    ap.add_argument("--recon_root", default="", help="round-trip dataset dir (per-clip original/roundtrip_holed/mask mp4)")
    ap.add_argument("--recon_weight", type=float, default=1.0)
    ap.add_argument("--frame0_dropout", type=float, default=0.0,
                    help="fraction of recon iters WITHOUT the frame-0 pin (num_condition_t=0): "
                         "kills the frame-0 shortcut so the warp must be used; pin-present iters "
                         "keep the deployment interface in-distribution.")
    ap.add_argument("--recon_sigma_mean", type=float, default=-1.2,
                    help="mean of ln(sigma) for recon training draws. Raise (e.g. 0.0) to train "
                         "the high-noise regime where the warp is the only signal.")
    ap.add_argument("--recon_sigma_std", type=float, default=1.2)
    ap.add_argument("--embedder_lr", type=float, default=0.0,
                    help="separate lr for the trainable x_embedder (vanilla arm); 0 = use --lr. "
                         "The from-scratch warp columns need ~10x the LoRA lr to come online.")
    ap.add_argument("--resume_lora", default="", help="LoRA checkpoint to resume from")
    ap.add_argument("--start_iter", type=int, default=0, help="iteration index to start from (for continuation)")
    ap.add_argument("--ckpt_every", type=int, default=1,
                    help="gradient-checkpoint every Nth DiT block (1=all [original], 0=off, "
                         "2=every other). 0/2 trade free VRAM for a faster update backward.")
    ap.add_argument("--checkpoint_name", default="Gen3C-Cosmos-7B",
                    help="checkpoints/<name>/model.pt to load into the GEN3C net (non-strict). Use "
                         "Cosmos-Predict1-7B-Video2World-vanilla for the base VDM ablation: the backbone "
                         "loads, GEN3C-only warp-conditioning layers stay at init and are trained via LoRA/recon.")
    ap.add_argument("--no_wandb", type=int, default=0)
    args = ap.parse_args()

    # ---- DDP: data-parallel across the GPUs this experiment owns ----
    import torch.distributed as dist
    WORLD = int(os.environ.get("WORLD_SIZE", "1"))
    RANK = int(os.environ.get("RANK", "0"))
    LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))
    ddp = WORLD > 1
    if ddp:
        # Long explicit timeout: ranks roll out / score independently for many minutes, so a
        # first-in rank can sit in the end-of-iter allreduce far longer than NCCL's ~10min
        # default (watchdog warned at 480s on the 4-rank run; a skew spike would abort the PG).
        from datetime import timedelta
        dist.init_process_group("nccl", timeout=timedelta(hours=3))
    torch.cuda.set_device(LOCAL_RANK)
    device = torch.device(f"cuda:{LOCAL_RANK}")
    is_main = (RANK == 0)
    # physical GPU id for THIS rank's reward models (co-located on the rank's own GPU)
    if args.gpu_ids:
        _gids = [int(x) for x in args.gpu_ids.split(",")]
        reward_gpu = _gids[LOCAL_RANK] if LOCAL_RANK < len(_gids) else args.reward_gpu
    else:
        reward_gpu = args.reward_gpu
    print(f"[fgrpo] rank {RANK}/{WORLD} local {LOCAL_RANK} device {device} reward_gpu {reward_gpu}", flush=True)

    def _allreduce_scalar(x, op=dist.ReduceOp.AVG):
        if not ddp:
            return x
        t = torch.tensor([float(x)], device=device)
        dist.all_reduce(t, op=op)
        return float(t.item())

    torch.set_grad_enabled(True)
    os.makedirs(args.out_dir, exist_ok=True)
    if args.clip_index:
        clip_pool = list(json.load(open(args.clip_index)).items())  # [(clip_id, meta), ...] full 10k pool
        items = None
        print(f"[fgrpo] FULL pool: {len(clip_pool)} clips, on-the-fly VGGT geometry", flush=True)
    else:
        clip_pool = None
        items = json.load(open(args.inputs))["items"]

    # ---- build policy: pipeline + LoRA ----
    # Register alt checkpoint names -> the SAME GEN3C architecture config, so --checkpoint_name
    # only swaps which model.pt is loaded (non-strict): vanilla V2W backbone loads, GEN3C-only
    # warp-conditioning layers stay at init (the "vanilla VDM" ablation).
    from cosmos_predict1.diffusion.inference.world_generation_pipeline import MODEL_NAME_DICT
    MODEL_NAME_DICT.setdefault(args.checkpoint_name, "GEN3C_Cosmos_7B")
    pipeline = Gen3cPipeline(
        inference_type="video2world", checkpoint_dir="checkpoints", checkpoint_name=args.checkpoint_name,
        prompt_upsampler_dir=None, enable_prompt_upsampler=False,
        offload_network=False, offload_tokenizer=False, offload_text_encoder_model=False,
        offload_prompt_upsampler=True, offload_guardrail_models=True,
        disable_guardrail=True, disable_prompt_encoder=False,
        guidance=args.guidance, num_steps=args.num_steps,
        height=args.height, width=args.width, fps=24, num_video_frames=args.num_frames, seed=args.seed)
    model = pipeline.model

    raw_cfg = get_fa_ca_qv_lora_config(first_nblocks=28, rank=args.lora_rank, scale=1)
    parsed = LayerControlConfigParser(config=raw_cfg).parse()
    add_lora_layers(model, parsed)
    n_lora = setup_lora_requires_grad(model)
    model.net.cuda()  # move freshly-added LoRA layers (created on CPU) onto the GPU
    print(f"[fgrpo] injected LoRA, {n_lora*1e-6:.2f}M trainable params", flush=True)

    # Gradient-checkpoint DiT transformer blocks so the update backward (56k-token latent)
    # stores fewer activations. Active only when grad is enabled, so the no_grad rollout is
    # unaffected. --ckpt_every: 1 = checkpoint every block (max VRAM saving, slowest backward,
    # the original behavior), N>1 = checkpoint every Nth block (VRAM-for-speed trade on big
    # cards), 0 = no checkpointing (fastest backward, ~4-5GB activations per block).
    import torch.utils.checkpoint as _cp

    def _wrap_ckpt(block):
        _orig = block.forward

        def _fwd(*a, **kw):
            if torch.is_grad_enabled():
                return _cp.checkpoint(_orig, *a, use_reentrant=False, **kw)
            return _orig(*a, **kw)
        block.forward = _fwd

    if args.ckpt_every > 0:
        for _bi, (_bn, _blk) in enumerate(model.net.blocks.items()):
            if _bi % args.ckpt_every == 0:
                _wrap_ckpt(_blk)
    print(f"[fgrpo] grad checkpointing: ckpt_every={args.ckpt_every} "
          f"({'off' if args.ckpt_every == 0 else 'every ' + str(args.ckpt_every) + ' block(s)'})", flush=True)
    # ---- vanilla-VDM ablation: fix the ONE tensor GEN3C widened vs the base checkpoint ----
    # net.x_embedder.proj.1.weight is (4096,328) in GEN3C vs (4096,72) vanilla: the input embedder
    # widened for warp-conditioning channels. non_strict load SKIPS it on shape mismatch, leaving
    # garbage init. Net input order is [x, input_mask, warp_pose] (general_dit_video_conditioned
    # forward), so: cols[:72] <- vanilla weight (pure V2W prior), cols[72:] <- 0 (warp initially
    # invisible), and make this ONE matrix trainable (it is not LoRA-wrapped) so recon/RL can
    # learn to read the warp buffers starting from the vanilla prior.
    extra_trainable = []
    if args.checkpoint_name != "Gen3C-Cosmos-7B":
        try:
            vsd = torch.load(f"checkpoints/{args.checkpoint_name}/model.pt", map_location="cpu",
                             weights_only=True, mmap=True)
        except Exception:
            vsd = torch.load(f"checkpoints/{args.checkpoint_name}/model.pt", map_location="cpu",
                             weights_only=False, mmap=True)
        if "model" in vsd:
            vsd = vsd["model"]
        vw = vsd["net.x_embedder.proj.1.weight"]
        # .net is a property (-> self.model.net), so the registered param path carries a
        # "model." prefix; match by suffix to be robust.
        _cands = {n: p for n, p in model.named_parameters() if n.endswith("x_embedder.proj.1.weight")}
        assert len(_cands) == 1, f"expected 1 x_embedder proj weight, got {list(_cands)}"
        pe = next(iter(_cands.values()))
        assert pe.shape[1] >= vw.shape[1], f"embedder cols {pe.shape} < vanilla {vw.shape}"
        with torch.no_grad():
            pe.zero_()
            pe[:, : vw.shape[1]].copy_(vw.to(pe.dtype))
        pe.requires_grad_(True)
        extra_trainable = [pe]
        del vsd, vw
        print(f"[fgrpo] vanilla-VDM init: x_embedder cols[:72]<-{args.checkpoint_name}, "
              f"cols[72:]=0, embedder trainable ({pe.numel()*1e-6:.2f}M params)", flush=True)

    lora_params = [p for _, p in get_all_lora_params(model)] + extra_trainable
    for p in lora_params:
        p.requires_grad_(True)
    # Sync LoRA init across ranks so all replicas start from identical weights.
    if ddp:
        for p in lora_params:
            dist.broadcast(p.data, src=0)
    # Separate LR for the (vanilla-arm) x_embedder: a from-scratch input adapter learns ~10x
    # too slowly at the LoRA lr (measured: warp-col norm grows linearly, parity ~1000 iters).
    _lora_only = [p for _, p in get_all_lora_params(model)]
    _groups = [{"params": _lora_only, "lr": args.lr}]
    if extra_trainable:
        _groups.append({"params": extra_trainable, "lr": (args.embedder_lr or args.lr)})
        print(f"[fgrpo] embedder lr = {args.embedder_lr or args.lr}", flush=True)
    opt = torch.optim.AdamW(_groups)

    # resume LoRA weights from a checkpoint (for continuation runs)
    if args.resume_lora and os.path.exists(args.resume_lora):
        sd = torch.load(args.resume_lora, map_location="cuda")
        msd = dict(model.named_parameters()); n = 0
        for k, v in sd.items():
            if k in msd:
                msd[k].data.copy_(v.to(msd[k].dtype)); n += 1
        print(f"[fgrpo] resumed {n}/{len(sd)} LoRA params from {args.resume_lora}", flush=True)

    # monkey-patch the sampler
    import types
    model.generate_samples_from_batch = types.MethodType(make_grpo_sampler(), model)
    model._grpo_ctx = dict(eta=args.eta, logp_reduce=args.logp_reduce, init_noise=None)

    moge = MoGeModel.from_pretrained("Ruicheng/moge-vitl").to(device)
    sigma_data = model.scheduler.config.sigma_data
    state_shape = model.state_shape  # [16,16,88,160] for 121f
    sel = [int(x) for x in np.linspace(0, args.num_frames - 1, args.score_frames)]

    from cosmos_predict1.diffusion.inference.gen3c_single_image import _predict_moge_depth

    # each rank samples its own prompts -> WORLD independent groups per iteration
    rng = np.random.RandomState(args.seed + RANK)
    log_path = os.path.join(args.out_dir, "train.log")
    hist = []

    # supervised-recon setup (round-trip masked -> original). Decision uses a rank-agnostic RNG
    # so all DDP ranks take the same branch (avoids collective deadlock); these runs are 1-GPU anyway.
    recon_clips = []
    recon_rng = np.random.RandomState(args.seed + 777)          # branch coin: MUST stay rank-synced
    recon_data_rng = np.random.RandomState(args.seed + 7770 + RANK)  # clip/warp draws: per-rank ->
    # each rank recons a DIFFERENT example (4x effective data; previously all ranks trained the
    # identical clip every recon iter). Safe: data choice affects no collective sequence.
    if args.recon_frac > 0 and args.recon_root:
        recon_clips = [os.path.basename(d.rstrip("/")) for d in glob.glob(os.path.join(args.recon_root, "*"))
                       if os.path.exists(os.path.join(d, "original.mp4"))]
    # recon enabled if precomputed round-trip clips OR full-pool on-the-fly
    recon_enabled = args.recon_frac > 0 and (clip_pool is not None or bool(recon_clips))
    if recon_enabled:
        print(f"[fgrpo] recon enabled: frac={args.recon_frac}, "
              f"{'on-the-fly full pool' if clip_pool is not None else str(len(recon_clips))+' precomputed clips'}", flush=True)

    use_wandb = is_main and not args.no_wandb
    wandb = None
    if use_wandb:
        try:
            import wandb as _wandb
            wandb = _wandb
            wandb.init(project=args.wandb_project, entity=args.wandb_entity,
                       name=(args.run_name or os.path.basename(args.out_dir.rstrip("/"))),
                       config={**vars(args), "world_size": WORLD})
            print("[fgrpo] wandb initialized", flush=True)
        except Exception as e:
            print(f"[fgrpo] wandb init failed ({e}); continuing without wandb", flush=True)
            use_wandb = False
    for it in range(args.start_iter, args.iters):
        if clip_pool is not None:
            cid, meta = clip_pool[rng.randint(len(clip_pool))]
            item = {"id": cid, "prompt": meta.get("caption", ""),
                    "trajectory": _RT_TRAJ[rng.randint(len(_RT_TRAJ))],
                    "movement_distance": 0.12, "camera_rotation": "center_facing"}
        else:
            item = items[rng.randint(len(items))] if args.prompts_per_iter == 1 else items[it % len(items)]
        round_dir = os.path.join(args.out_dir, f"iter{it:04d}", f"rank{RANK}")
        os.makedirs(round_dir, exist_ok=True)
        # video_iter must be RANK-INDEPENDENT: it gates the recon-vs-RL branch, and under DDP
        # every rank MUST take the same branch (different branches issue different collective
        # sequences -> NCCL ops pair up wrong across ranks -> permanent spin deadlock; this
        # exact bug: use_wandb is rank0-only, so on video iters rank0 went RL while ranks1-3
        # went recon). Saving/uploading stays rank0-gated via want_video.
        video_iter = args.video_every > 0 and (it % args.video_every == 0)
        want_video = use_wandb and video_iter

        # ---- 50%-style supervised recon iteration (no reward; recon loss only) ----
        # recon on ~recon_frac of iters, but NEVER on a video-boundary iter -> a real reshoot
        # sample is generated + uploaded every video_every steps (regular, not random).
        # EXCEPTION: recon_frac >= 1.0 (recon-only warmup) recons on ALL iters; video iters
        # then upload the recon GT/warp/x0-pred triplet instead of reshoot samples.
        # NOTE: this branch condition must stay rank-identical (see DDP deadlock post-mortem).
        if recon_enabled and recon_rng.rand() < args.recon_frac and (args.recon_frac >= 1.0 or not video_iter):
            opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
            if clip_pool is not None:
                rclip = clip_pool[recon_data_rng.randint(len(clip_pool))][0]
                orig_pix, cstate, cmask, hole_frac = make_recon_batch(rclip, args, device, args.vggt_root, recon_data_rng)
            else:
                rclip = recon_clips[recon_data_rng.randint(len(recon_clips))]
                orig_pix, cstate, cmask = load_recon_batch(args.recon_root, rclip, args.num_frames, device)
                hole_frac = None
            # frame-0 dropout: on ~frame0_dropout of recon iters, drop the pinned frame
            # (num_condition_t=0) so the warp is the ONLY scene signal (kills the shortcut).
            # Per-rank data choice; affects no collective sequence.
            nct = 0 if (args.frame0_dropout > 0 and recon_data_rng.rand() < args.frame0_dropout) else 1
            # want_video is rank0-only: safe, return_pred adds no collectives (viz only)
            if want_video:
                loss, x0_pred_lat, x0_nw_lat, x0_s80_lat, viz_sigma, warp_effect = recon_step(
                    model, orig_pix, cstate, cmask, args, sigma_data, num_condition_t=nct,
                    return_pred=True)
            else:
                loss = recon_step(model, orig_pix, cstate, cmask, args, sigma_data,
                                  num_condition_t=nct)
            loss.backward()
            if ddp:
                for p in lora_params:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0); opt.step()
            rl = _allreduce_scalar(float(loss.detach()))
            # ---- recon inspection: upload GT / warped input / x0-pred to wandb (rank0 only) ----
            recon_viz = None
            if want_video:
                try:
                    with torch.no_grad():
                        pred_pix = model.decode(x0_pred_lat)     # (1,3,T,H,W) [-1,1]
                        pred_nw_pix = model.decode(x0_nw_lat)
                        pred_s80_pix = model.decode(x0_s80_lat)
                    def _tovid(t):  # (1,3,T,H,W)[-1,1] -> (T,H,W,3) uint8
                        return ((t[0].permute(1, 2, 3, 0).float().clamp(-1, 1) + 1) * 127.5).to(torch.uint8).cpu().numpy()
                    _wv = (cstate[0, :, 0].permute(0, 2, 3, 1).float().clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
                    recon_viz = {"recon/warp_effect": warp_effect, "recon/viz_sigma": viz_sigma}
                    for _nm, _arr, _cap in [("gt", _tovid(orig_pix), f"{rclip} GT (original)"),
                                            ("warp", _wv, f"{rclip} roundtrip warp (black=holes, "
                                                          f"{'' if hole_frac is None else f'{hole_frac:.1%} '}holes)"),
                                            ("pred", _tovid(pred_pix), f"{rclip} TRAINING x0_pred (the loss tensor) "
                                                                       f"@ training sigma={viz_sigma:.3f}"),
                                            ("pred_nowarp", _tovid(pred_nw_pix),
                                             f"{rclip} counterfactual: warp ZEROED, same noise/sigma; "
                                             f"warp_effect={warp_effect:.4f} (0 = warp ignored)"),
                                            ("pred_sigma80", _tovid(pred_s80_pix),
                                             f"{rclip} one-step x0-pred from PURE NOISE (sigma=80; "
                                             f"~100% model output; expect blur, judge structure)")]:
                        _p = os.path.join(round_dir, f"recon_{_nm}.mp4")
                        save_video(video=_arr, fps=24, H=_arr.shape[1], W=_arr.shape[2],
                                   video_save_quality=5, video_save_path=_p)
                        recon_viz[f"recon/{_nm}"] = wandb.Video(_p, caption=_cap, format="mp4")
                    del pred_pix, pred_nw_pix, pred_s80_pix, x0_pred_lat, x0_nw_lat, x0_s80_lat
                except Exception as _e:
                    print(f"[fgrpo] recon viz failed (non-fatal): {_e}", flush=True)
                    recon_viz = None
            del orig_pix, cstate, cmask, loss; torch.cuda.empty_cache()
            if is_main:
                rec = dict(iter=it, mode="recon", clip=rclip, recon_loss=rl, holes=hole_frac,
                           pin=nct, R_hps_mean=None, R_geo_mean=None, world=WORLD)
                hist.append(rec)
                with open(log_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"[fgrpo] it{it} RECON clip={rclip[:18]} loss={rl:.4f} "
                      f"holes={hole_frac if hole_frac is None else round(hole_frac, 3)}", flush=True)
                if use_wandb:
                    wlog = {"recon/loss": rl, "iter": it}
                    if hole_frac is not None:
                        wlog["recon/holes"] = hole_frac
                    if recon_viz:
                        wlog.update(recon_viz)
                    wandb.log(wlog, step=it)
                if (it + 1) % args.save_every == 0 or it == args.iters - 1:
                    torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
                               os.path.join(args.out_dir, f"lora_iter{it:04d}.pt"))
            shutil.rmtree(round_dir, ignore_errors=True)
            continue

        # ---- build DYNAMIC warp conditioning (Cache4D from per-frame VGGT geometry) ----
        # target frame t warps from source frame t -> scene stays in motion (not frozen).
        warp_img, warp_msk, gw2c, gK, ref_image_path = build_4d_conditioning(item, args, device, args.vggt_root)
        tgt_npy = os.path.join(round_dir, "target_w2c.npy")
        np.save(tgt_npy, gw2c[0, sel].detach().cpu().numpy())

        # the "initial reshoot" = warp-rendered conditioning video (black = disoccluded holes
        # the model must inpaint). Shared across the group; save once when logging videos.
        warp_mp4 = None
        if want_video:
            # warp valid region is already [0,1]; holes are filled with -1 by forward_warp.
            # Just clamp -> valid colors preserved, holes go black. (Do NOT (wv+1)/2 remap:
            # that squashes valid [0,1] into [0.5,1] and washes the warp toward white.)
            wv = warp_img[0, :, 0].float().clamp(0, 1)  # (T,3,H,W), buffer 0 = input-view warp
            wv = (wv.permute(0, 2, 3, 1) * 255).to(torch.uint8).cpu().numpy()  # (T,H,W,3)
            warp_mp4 = os.path.join(round_dir, "warp_input.mp4")
            save_video(video=wv, fps=24, H=wv.shape[1], W=wv.shape[2],
                       video_save_quality=5, video_save_path=warp_mp4)

        # ---- rollout the group ----
        samples = []
        t0 = time.time()
        for g in range(args.group_size):
            torch.manual_seed(1000 * (it + 1) + g)
            init_noise = torch.randn(size=(1,) + tuple(state_shape), **model.tensor_kwargs) * model.scheduler.init_noise_sigma
            model._grpo_ctx["init_noise"] = init_noise
            with torch.no_grad():
                out = pipeline.generate(prompt=item["prompt"], image_path=ref_image_path,
                                        negative_prompt="", rendered_warp_images=warp_img, rendered_warp_masks=warp_msk)
            video, _ = out  # uint8 (T,H,W,C)
            # warp-fidelity: masked L1 vs the warp conditioning on the scored frames.
            # Valid warp pixels ARE the partial ground truth of the reshoot (source content
            # re-projected to the target view); holes stay unsupervised (HPS's job).
            fid_l1 = None; fill_dark = None
            if args.with_fid:
                with torch.no_grad():
                    gf = torch.from_numpy(video[sel]).to(device).float() / 255.0          # (S,H,W,3)
                    wf = warp_img[0, sel, 0].float().clamp(0, 1).permute(0, 2, 3, 1)      # (S,H,W,3)
                    mm = (warp_msk[0, sel, 0].float() > 0.5).permute(0, 2, 3, 1).float()  # (S,H,W,1)
                    fid_l1 = float(((gf - wf).abs() * mm).sum() / (mm.sum() * 3).clamp(min=1))
                    # hole-fill: fraction of HOLE pixels left near-black (void-copying). fid is
                    # valid-area-only, so without this term copying the warp verbatim (voids
                    # included) is a degenerate optimum (measured: 76% of hole pixels near-black).
                    hh = 1.0 - mm[..., 0]                                                 # (S,H,W) holes
                    luma = gf.mean(dim=3)                                                 # (S,H,W)
                    fill_dark = float(((luma < 0.08).float() * hh).sum() / hh.sum().clamp(min=1))
                    del gf, wf, mm, hh, luma
            sdir = os.path.join(round_dir, f"s{g}"); os.makedirs(sdir, exist_ok=True)
            fps_ = []
            for j, s in enumerate(sel):
                fp = os.path.join(sdir, f"f{j:03d}.png"); Image.fromarray(video[s]).save(fp); fps_.append(os.path.abspath(fp))
            # stash trajectory + conditions for this sample
            torch.save({"traj": model._grpo_last["traj"]}, os.path.join(sdir, "traj.pt"))
            mp4 = None
            if want_video:
                mp4 = os.path.join(sdir, "video.mp4")
                save_video(video=video, fps=24, H=video.shape[1], W=video.shape[2],
                           video_save_quality=5, video_save_path=mp4)
            samples.append(dict(sample_id=f"iter{it:04d}/r{RANK}/s{g}", g=g, frames=fps_, prompt=item["prompt"],
                                target_w2c_npy=os.path.abspath(tgt_npy), traj_file=os.path.join(sdir, "traj.pt"),
                                mp4=mp4, fid_l1=fid_l1, fill_dark=fill_dark))
        gen_dt = time.time() - t0

        # conditions are identical across the group (same warp/prompt); keep the last built pair
        condition, uncondition = model._grpo_cond

        # ---- score + advantages ---- (free cached activations so reward models fit if co-located)
        torch.cuda.empty_cache()
        hps, geo = score_group(round_dir, samples, args.with_geo, args.lambda_geo, reward_gpu)
        R = []
        for s in samples:
            h = hps[s["sample_id"]]["hps"]
            gscore = geo.get(s["sample_id"], {}).get("geo") if args.with_geo else None
            s["hps"] = h; s["geo"] = gscore
            R.append(h)
        R = np.array(R, dtype=np.float64)
        Rh = R.copy()
        def z(a):
            sd = a.std(); return (a - a.mean()) / (sd if sd > 1e-6 else 1.0)
        reward = z(Rh)
        if args.with_geo:
            G = np.array([s["geo"] if s["geo"] is not None else 0.0 for s in samples])
            reward = reward + args.lambda_geo * z(G)
        fid_mean = None; fill_mean = None
        if args.with_fid:
            # fidelity reward = NEGATIVE masked L1 vs the warp (higher = more faithful)
            Fl1 = np.array([s["fid_l1"] if s["fid_l1"] is not None else 1.0 for s in samples])
            fid_mean = float(Fl1.mean())
            reward = reward + args.lambda_fid * z(-Fl1)
            # hole-fill reward = NEGATIVE near-black fraction inside holes (punish void-copying)
            Dk = np.array([s["fill_dark"] if s["fill_dark"] is not None else 1.0 for s in samples])
            fill_mean = float(Dk.mean())
            reward = reward + args.lambda_fill * z(-Dk)
        adv = reward  # group-relative advantage (already standardized)

        # all-garbage gate: if even the group's BEST sample is unfaithful to the warp, there is
        # no meaningful "least bad" -> skip this update (rank-local; DDP-safe because the grad
        # allreduce below runs regardless, contributing zeros).
        do_update = True
        if args.with_fid and args.fid_gate > 0:
            best_l1 = float(min(s["fid_l1"] for s in samples if s["fid_l1"] is not None)) \
                if any(s["fid_l1"] is not None for s in samples) else 0.0
            do_update = best_l1 < args.fid_gate
            if not do_update:
                print(f"[fgrpo] it{it} GATED: best fid_l1={best_l1:.3f} >= {args.fid_gate} "
                      f"(all-garbage group; contributing zero grads)", flush=True)

        # ---- PPO-clipped policy-gradient update ----
        # Memory: backprop through only the conditional DiT forward; the CFG uncond branch is
        # computed under no_grad (treated as a constant baseline). Values are unchanged (same
        # weights -> ratio ~= 1); only the retained-activation footprint is halved.
        opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        loss_val = 0.0; n_terms = 0
        for s, a in (zip(samples, adv) if do_update else []):
            traj = torch.load(s["traj_file"])["traj"]
            valid = [k for k, st in enumerate(traj) if st["logp_old"] is not None]
            pick = rng.choice(valid, size=min(args.grad_steps, len(valid)), replace=False)
            for k in pick:
                st = traj[k]
                sigma = torch.tensor(st["sigma"], **model.tensor_kwargs)
                sigma_next = torch.tensor(st["sigma_next"], **model.tensor_kwargs)
                new_xt = st["new_xt"].to(device).to(model.tensor_kwargs["dtype"])
                xt_next = st["xt_next"].to(device).to(model.tensor_kwargs["dtype"])
                indicator = st["indicator"].to(device)
                new_xt_scaled = new_xt / ((sigma ** 2 + sigma_data ** 2) ** 0.5)
                tt = (0.25 * torch.log(sigma)).to(**model.tensor_kwargs)
                with torch.no_grad():
                    nou = model.net(x=new_xt_scaled, timesteps=tt, **uncondition.to_dict())
                noc = model.net(x=new_xt_scaled, timesteps=tt, **condition.to_dict())
                net_output = noc + args.guidance * (noc - nou)
                latent_unscaled = model._reverse_precondition_output(condition.gt_latent, xt=new_xt, sigma=sigma)
                new_output = indicator * latent_unscaled + (1 - indicator) * net_output
                c_skip = sigma_data ** 2 / (sigma ** 2 + sigma_data ** 2)
                c_out = sigma * sigma_data / (sigma ** 2 + sigma_data ** 2) ** 0.5
                x0_pred = c_skip * new_xt + c_out * new_output
                mean = new_xt + (new_xt - x0_pred) / sigma * (sigma_next - sigma)
                var = torch.clamp(sigma ** 2 - sigma_next ** 2, min=0.0)
                std = float(args.eta) * torch.sqrt(var)
                gen_mask = (1 - indicator)
                logp_new = _gauss_logp(xt_next, mean, std, gen_mask, args.logp_reduce)
                ratio = torch.exp(logp_new - st["logp_old"])
                unclipped = ratio * float(a)
                clipped = torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * float(a)
                loss = -torch.min(unclipped, clipped) / (len(samples) * len(pick))
                loss.backward()
                loss_val += float(loss.detach()); n_terms += 1
                del noc, nou, net_output, new_output, x0_pred, mean, logp_new, loss
                torch.cuda.empty_cache()
        # average LoRA gradients across data-parallel ranks so all replicas step identically
        if ddp:
            for p in lora_params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()

        # ---- metrics (averaged across ranks) + logging ----
        loc_hps = float(Rh.mean()); loc_hps_max = float(Rh.max())
        loc_geo = (float(np.mean([s["geo"] for s in samples if s["geo"] is not None]))
                   if args.with_geo else None)
        hps_mean = _allreduce_scalar(loc_hps)
        hps_max = _allreduce_scalar(loc_hps_max, op=dist.ReduceOp.MAX)
        geo_mean = _allreduce_scalar(loc_geo) if args.with_geo else None
        fid_l1_mean = _allreduce_scalar(fid_mean) if (args.with_fid and fid_mean is not None) else None
        loss_mean = _allreduce_scalar(loss_val)
        fill_dark_mean = _allreduce_scalar(fill_mean) if (args.with_fid and fill_mean is not None) else None
        rec = dict(iter=it, item=item.get("id") or item.get("image_path", ""), traj=item.get("trajectory"),
                   R_hps_mean=hps_mean, R_geo_mean=geo_mean, R_hps_max=hps_max,
                   fid_l1=fid_l1_mean, fill_dark=fill_dark_mean, gated=(not do_update),
                   loss=loss_mean, gen_s=round(gen_dt, 1), n_terms=n_terms, world=WORLD)
        if is_main:
            hist.append(rec)
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[fgrpo] it{it} hps={hps_mean:.3f}(max {hps_max:.3f}) "
                  f"geo={geo_mean} fid_l1={fid_l1_mean} loss={loss_mean:.5f} gen={rec['gen_s']}s", flush=True)
            if use_wandb:
                wlog = {"reward/hps_mean": hps_mean, "reward/hps_max": hps_max,
                        "train/loss": loss_mean, "train/gen_s": rec["gen_s"], "iter": it}
                if args.with_geo and geo_mean is not None:
                    wlog["reward/geo_mean"] = geo_mean
                if fid_l1_mean is not None:
                    wlog["reward/fid_l1"] = fid_l1_mean  # masked L1 vs warp; LOWER = more faithful
                if fill_dark_mean is not None:
                    wlog["reward/fill_dark"] = fill_dark_mean  # near-black frac in holes; LOWER = better inpainting
                # upload best + worst rollout video for qualitative inspection
                if want_video:
                    vids = [s for s in samples if s.get("mp4") and os.path.exists(s["mp4"])]
                    if vids:
                        best = max(vids, key=lambda s: (s.get("hps") or -1e9)
                                   + (args.lambda_geo * (s.get("geo") or 0) if args.with_geo else 0))
                        worst = min(vids, key=lambda s: (s.get("hps") or 1e9)
                                    + (args.lambda_geo * (s.get("geo") or 0) if args.with_geo else 0))
                        cap = f"it{it} {item.get('id','?')[:20]} {item.get('trajectory')}"
                        wlog["samples/best"] = wandb.Video(best["mp4"], caption=f"{cap} best hps={best.get('hps'):.2f} geo={best.get('geo')}", fps=24, format="mp4")
                        wlog["samples/worst"] = wandb.Video(worst["mp4"], caption=f"{cap} worst hps={worst.get('hps'):.2f} geo={worst.get('geo')}", fps=24, format="mp4")
                        # also upload the ORIGINAL source clip (the input image's video) for comparison
                        orig = os.path.join("/NHNHOME/datasets/openvid/videos", item.get("id", ""))
                        if os.path.exists(orig):
                            wlog["samples/original"] = wandb.Video(orig, caption=f"{cap} ORIGINAL source clip", format="mp4")
                        # and the initial warp-conditioning video (black areas = disocclusion holes)
                        if warp_mp4 and os.path.exists(warp_mp4):
                            wlog["samples/warp_input"] = wandb.Video(warp_mp4, caption=f"{cap} initial reshoot (warp; black=holes to inpaint)", format="mp4")
                wandb.log(wlog, step=it)

        if is_main and ((it + 1) % args.save_every == 0 or it == args.iters - 1):
            ckpt = os.path.join(args.out_dir, f"lora_iter{it:04d}.pt")
            torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}, ckpt)
            print(f"[fgrpo] saved {ckpt}", flush=True)

        # cleanup THIS RANK's own rollout data (traj latents + frames) to stay under disk quota.
        # Delete only round_dir (iter/rankN), never the shared iter dir -- otherwise one rank
        # wipes the other's videos mid wandb-upload (FileNotFound race).
        shutil.rmtree(round_dir, ignore_errors=True)

    if is_main:
        json.dump(hist, open(os.path.join(args.out_dir, "history.json"), "w"))
        if use_wandb:
            wandb.finish()
    if ddp:
        dist.barrier()
        dist.destroy_process_group()
    print("[fgrpo] done", flush=True)


if __name__ == "__main__":
    main()

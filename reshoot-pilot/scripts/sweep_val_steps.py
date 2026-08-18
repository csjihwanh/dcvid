#!/usr/bin/env python
"""Does --val-steps 2 explain the drop in visual quality, or has the LoRA degraded?

Run v2 sets --val-steps 2, where run v1 used the default 8. The v2 validation videos show
a crosshatch/lattice texture in V_mid that v1's do not, and the same texture survives into
V_final. Two candidate causes, and they are separable only by holding one of them fixed:

  A. sampler   -- 2 explicit-Euler steps cannot resolve content the model has to invent.
                  At step 0 V_mid barely moves (val_vmid_camera_motion 0.0037), so there
                  is nothing to invent and 2 steps look clean; once the LoRA learns to
                  move the camera (0.034) the same 2 steps must synthesise new geometry.
  B. weights   -- the fused objective at effective batch 32 has damaged appearance while
                  improving the trajectory metric.

Holding the checkpoint fixed and sweeping only the step count answers it: if the lattice
disappears at 8 steps with the SAME weights, the cause is A and nothing about training is
wrong. `base` (LoRA zeroed) at each step count is the second control -- it shows what the
step count alone does to an untrained model.

V_final is comparable to the ground truth on covered pixels: target_trajectory transplants
the GT relative motion into VGGT's gauge, so a correct reshoot re-renders the real video.
`tv` and `hf` are artifact proxies -- the lattice is periodic high-frequency energy, so it
raises both well above the ground truth's own values.

  CUDA_VISIBLE_DEVICES=4 python scripts/sweep_val_steps.py --shard 0 --num-shards 4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rsp.conventions import apply_pose_scale  # noqa: E402
from rsp.datasource import load_cameras, load_depth, load_rgb  # noqa: E402
from rsp.geometry import FrozenVGGT, metric_to_vggt_scale, target_trajectory, to_4x4  # noqa: E402
from rsp.pipeline import ReshootPipeline  # noqa: E402
from rsp.validation import trajectory_error, vggt_camera_motion  # noqa: E402
from rsp.video_io import save_video  # noqa: E402
from rsp.warp import render_anchor, unproject_to_world  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def masked_psnr(a, b, mask) -> float:
    if mask.sum() < 16:
        return float("nan")
    se = ((a - b) ** 2).mean(dim=1)
    return float(-10.0 * torch.log10(se[mask].mean().clamp_min(1e-12)))


def tv(v: torch.Tensor) -> float:
    """Mean absolute spatial gradient. A lattice artifact is pure gradient energy."""
    x = v.float()
    return float((x[..., 1:, :] - x[..., :-1, :]).abs().mean()
                 + (x[..., :, 1:] - x[..., :, :-1]).abs().mean())


def hf(v: torch.Tensor) -> float:
    """Fraction of 2-D spectral power above half-Nyquist, averaged over frames/channels.

    Natural video puts almost all its power low; a periodic splat-grid texture puts a
    disproportionate share in the top octave, which blur cannot imitate.
    """
    x = v.float().mean(dim=1)                          # (S,H,W), luma-ish
    F = torch.fft.rfft2(x - x.mean(dim=(-2, -1), keepdim=True))
    p = (F.real ** 2 + F.imag ** 2)
    H, W = p.shape[-2], p.shape[-1]
    fy = torch.fft.fftfreq(x.shape[-2], device=x.device).abs()[:, None]
    fx = torch.fft.rfftfreq(x.shape[-1], device=x.device)[None, :]
    r = torch.sqrt(fy ** 2 + fx ** 2)
    hi = (r > 0.25)                                    # > half of Nyquist radius
    return float(p[..., hi].sum() / p.sum().clamp_min(1e-12))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-dir", type=Path, default=ROOT / "data_index_spatialvid")
    ap.add_argument("--config-dir", type=Path, default=ROOT / "configs_spatialvid_v2")
    ap.add_argument("--ckpt", type=Path,
                    default=ROOT / "outputs" / "setting2_spatialvid_v2" / "ckpt" / "last.pt")
    ap.add_argument("--steps", type=int, nargs="+", default=[2, 4, 8, 16])
    ap.add_argument("--n-clips", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--frames", type=int, default=17)
    ap.add_argument("--height", type=int, default=224)
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--sigma", type=float, default=1.1)
    ap.add_argument("--splat-radius", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--adapter-depth", type=int, default=1)
    ap.add_argument("--save-video-clip", type=int, default=0,
                    help="write mp4s for this clip index (within the shard)")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "sweep_val_steps")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    dev = "cuda:0"

    fixed = json.loads((a.config_dir / "fixed_validation_samples.json").read_text())
    clips = fixed["high"][: a.n_clips][a.shard :: a.num_shards]
    print(f"[shard {a.shard}] {len(clips)} clips, steps {a.steps}", flush=True)

    pipe = ReshootPipeline(device=dev, lora_rank=a.lora_rank, adapter_depth=a.adapter_depth)
    vggt = FrozenVGGT(device=dev)

    ck = torch.load(a.ckpt, map_location="cpu")
    print(f"[shard {a.shard}] ckpt step={ck.get('step')} opt_steps={ck.get('opt_steps')}", flush=True)
    # `base` keeps the LoRA at its init (B=0 -> identity), so it is the untrained model.
    trained_lora = {k: v.clone() for k, v in ck["lora"].items()}
    zero_lora = {k: torch.zeros_like(v) for k, v in ck["lora"].items()}
    adapter_trained = ck["adapter"]
    adapter_zero = {k: torch.zeros_like(v) for k, v in adapter_trained.items()}

    rows = []
    for ci, win in enumerate(clips):
        idx = win["frames"][: a.frames]
        gt = load_rgb(win["path"], idx, size=(a.width, a.height)).to(dev)
        E_gt, _ = load_cameras(win["path"])
        E_gt = apply_pose_scale(E_gt, float(win.get("pose_scale", 1.0)))[idx].to(dev)
        depth_dv = load_depth(win["path"], idx).to(dev)
        ctx = pipe.encode_text([win["caption"]])
        lat_shape = pipe.latent_shape(a.frames, a.height, a.width)
        img_lat = pipe.encode_video(gt[:1].repeat(a.frames, 1, 1, 1))

        gt_row = {"clip": ci, "path": win["path"], "arm": "gt", "steps": 0,
                  "tv": tv(gt), "hf": hf(gt)}
        rows.append(gt_row)
        print(json.dumps(gt_row), flush=True)

        for arm, lora_sd, adapter_sd in (("trained", trained_lora, adapter_trained),
                                         ("base", zero_lora, adapter_zero)):
            pipe.model.load_state_dict(lora_sd, strict=False)
            pipe.adapter.load_state_dict(adapter_sd)
            for n_steps in a.steps:
                with torch.no_grad():
                    mid_lat = pipe.differentiable_sample(img_lat, ctx, lat_shape,
                                                         steps=n_steps, seed=a.seed,
                                                         checkpoint_steps=False)
                    v_mid = pipe.decode_latent(mid_lat).clamp(0, 1)
                    mid_stats, pred = vggt_camera_motion(vggt, v_mid)
                    world = unproject_to_world(pred["depth"], pred["extrinsics"],
                                               pred["intrinsics"])
                    s = metric_to_vggt_scale(pred["depth"], depth_dv)
                    R_n, t_n = target_trajectory(E_gt.to(world.dtype),
                                                 pred["extrinsics"].to(world.dtype),
                                                 trans_scale=s.to(world.dtype))
                    A, alpha, _ = render_anchor(v_mid, world, R_n.to(world.dtype),
                                                t_n.to(world.dtype), pred["intrinsics"],
                                                sigma=a.sigma, radius=a.splat_radius)
                    z_a = pipe.encode_video(A.clamp(0, 1))
                    a_lat = torch.nn.functional.interpolate(
                        alpha[None, None].float(), size=tuple(z_a.shape[-3:]),
                        mode="trilinear", align_corners=False)[0]
                    pipe.adapter.set_condition(z_a[None], a_lat[None])
                    try:
                        fin_lat = pipe.differentiable_sample(img_lat, ctx, lat_shape,
                                                             steps=n_steps, seed=a.seed,
                                                             checkpoint_steps=False)
                        v_fin = pipe.decode_latent(fin_lat).clamp(0, 1)
                    finally:
                        pipe.adapter.set_condition(None, None)

                    E_tgt = to_4x4(torch.cat([R_n, t_n[..., None]], -1))
                    err = trajectory_error(to_4x4(vggt(v_fin)["extrinsics"]).double().cpu(),
                                           E_tgt.double().cpu())

                row = {"clip": ci, "path": win["path"], "arm": arm, "steps": n_steps,
                       "mid_tv": tv(v_mid), "mid_hf": hf(v_mid),
                       "fin_tv": tv(v_fin), "fin_hf": hf(v_fin),
                       "fin_psnr_vs_gt": masked_psnr(v_fin, gt, alpha > 0.5),
                       "anchor_psnr_vs_gt": masked_psnr(A.clamp(0, 1), gt, alpha > 0.5),
                       "coverage": float(alpha.mean()),
                       "vmid_motion": mid_stats.get("vggt_motion_score", float("nan")),
                       "rot_err_deg": err["traj_rot_err_deg_mean"],
                       "trans_err_rel": err["traj_trans_err_rel"]}
                rows.append(row)
                print(json.dumps(row), flush=True)

                if ci == a.save_video_clip:
                    save_video(a.out / f"s{a.shard}_{arm}_{n_steps}_mid.mp4", v_mid, fps=8)
                    save_video(a.out / f"s{a.shard}_{arm}_{n_steps}_final.mp4", v_fin, fps=8)
        if ci == a.save_video_clip:
            save_video(a.out / f"s{a.shard}_gt.mp4", gt, fps=8)

    (a.out / f"shard{a.shard}.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows))
    print(f"[shard {a.shard}] done", flush=True)


if __name__ == "__main__":
    main()

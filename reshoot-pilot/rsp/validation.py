"""Section 20 qualitative logging + section 22 camera diagnostics.

These are the numbers the pilot actually exists to produce. Everything here is an
evaluation forward, so torch.no_grad() is allowed (section 20) -- and none of these
tensors is ever fed back into training.

Two questions, one metric each:

  1. Does intermediate supervision make V_mid more camera-stable?
     -> run frozen VGGT on V_mid and measure its own relative camera motion.

  2. Does that improve the reshoot?
     -> run frozen VGGT on V_final and compare its relative trajectory against the
        DynamicVerse target. VGGT's reconstruction scale is arbitrary and differs per
        clip, so translations are compared only after a similarity (scale) alignment;
        rotations need no alignment because they are already scale-free.
"""
from __future__ import annotations

from pathlib import Path

import torch

from .camera_motion import window_motion
from .conventions import camera_centres, geodesic_angle, invert_rigid
from .geometry import to_4x4
from .video_io import save_video
from .warp import render_anchor, unproject_to_world


def _rel(E: torch.Tensor) -> torch.Tensor:
    return E @ invert_rigid(E[:1])


def trajectory_error(E_est_w2c: torch.Tensor, E_tgt_w2c: torch.Tensor) -> dict:
    """Relative-trajectory error between an estimated and a target camera path.

    Both are reduced to motion relative to frame 0 first, so the two world frames need
    not agree. Translation is then scale-aligned by the least-squares scalar s that
    minimises ||s*C_est - C_tgt||, because a monocular reconstruction fixes geometry
    only up to scale and an unaligned comparison would report that gauge freedom as error.
    """
    rel_e, rel_t = _rel(E_est_w2c), _rel(E_tgt_w2c)
    rot_err = geodesic_angle(rel_e[:, :3, :3], rel_t[:, :3, :3])

    Ce, Ct = camera_centres(rel_e), camera_centres(rel_t)
    denom = (Ce * Ce).sum()
    s = ((Ce * Ct).sum() / denom) if float(denom) > 1e-12 else torch.tensor(1.0, device=Ce.device)
    trans_err = (s * Ce - Ct).norm(dim=-1)
    scale_t = Ct.norm(dim=-1).mean().clamp(min=1e-6)

    return {
        "traj_rot_err_deg_mean": float(torch.rad2deg(rot_err).mean()),
        "traj_rot_err_deg_max": float(torch.rad2deg(rot_err).max()),
        "traj_trans_err_mean": float(trans_err.mean()),
        "traj_trans_err_rel": float(trans_err.mean() / scale_t),
        "traj_scale_factor": float(s),
    }


def vggt_camera_motion(vggt, video: torch.Tensor) -> dict:
    """Relative camera motion of a generated clip, as seen by frozen VGGT."""
    pred = vggt(video)
    E = to_4x4(pred["extrinsics"])
    depth = pred["depth"]
    med = float(depth.median())
    m = window_motion(E.double().cpu(), depth_median=med)
    return {"vggt_" + k: v for k, v in m.items() if v is not None}, pred


@torch.no_grad()
def run_validation(pipe, vggt, fixed, args, step: int, out_root: Path, wandb_run=None):
    """Fixed-sample qualitative + diagnostic pass. Deterministic seed, no training tensors."""
    out = Path(out_root) / f"step_{step:06d}"
    out.mkdir(parents=True, exist_ok=True)
    metrics: dict[str, float] = {}
    videos: dict[str, Path] = {}

    from .dynamicverse import load_cameras, load_rgb

    # ---------------------------------------------------------------- HIGH samples
    rot_errs, trans_errs, mid_motions, covs = [], [], [], []
    for i, win in enumerate(fixed["high"][: args.val_high]):
        idx = win["frames"][: args.frames]
        gt = load_rgb(win["path"], idx, size=(args.width, args.height)).to(pipe.device)
        E_gt, _ = load_cameras(win["path"])
        E_gt = E_gt[idx].to(pipe.device)

        ctx = pipe.encode_text([win["caption"]])
        lat_shape = pipe.latent_shape(args.frames, args.height, args.width)
        img_lat = pipe.encode_video(gt[:1].repeat(args.frames, 1, 1, 1))

        # V_mid with the same sampler as training but more steps (quality, not gradient)
        mid_lat = pipe.differentiable_sample(img_lat, ctx, lat_shape, steps=args.val_steps,
                                             seed=args.seed, checkpoint_steps=False)
        v_mid = pipe.decode_latent(mid_lat).clamp(0, 1)

        mid_stats, pred = vggt_camera_motion(vggt, v_mid)
        mid_motions.append(mid_stats.get("vggt_motion_score", float("nan")))

        world = unproject_to_world(pred["depth"], pred["extrinsics"], pred["intrinsics"])
        from .geometry import target_trajectory
        R_new, t_new = target_trajectory(E_gt.to(world.dtype),
                                         pred["extrinsics"].to(E_gt.dtype).float())
        A, alpha, _ = render_anchor(v_mid, world, R_new.to(world.dtype), t_new.to(world.dtype),
                                    pred["intrinsics"], sigma=args.sigma, radius=args.splat_radius)
        covs.append(float(alpha.mean()))

        # V_final: full sampling with the anchor condition active (Role B)
        z_a = pipe.encode_video(A.clamp(0, 1))
        a_lat = torch.nn.functional.interpolate(
            alpha[None, None].float(), size=tuple(z_a.shape[-3:]),
            mode="trilinear", align_corners=False)[0]
        pipe.adapter.set_condition(z_a[None], a_lat[None])
        try:
            fin_lat = pipe.differentiable_sample(img_lat, ctx, lat_shape, steps=args.val_steps,
                                                 seed=args.seed, checkpoint_steps=False)
            v_final = pipe.decode_latent(fin_lat).clamp(0, 1)
        finally:
            pipe.adapter.set_condition(None, None)

        # target trajectory in VGGT's frame, and what V_final actually realised
        E_target = torch.stack([torch.cat([torch.cat([R_new[t], t_new[t][:, None]], -1),
                                           torch.tensor([[0., 0., 0., 1.]], device=R_new.device,
                                                        dtype=R_new.dtype)], 0)
                                for t in range(R_new.shape[0])])
        pred_fin = vggt(v_final)
        err = trajectory_error(to_4x4(pred_fin["extrinsics"]).double().cpu(),
                               E_target.double().cpu())
        rot_errs.append(err["traj_rot_err_deg_mean"])
        trans_errs.append(err["traj_trans_err_rel"])

        tag = f"high{i}"
        for name, frames in (("gt", gt), ("mid", v_mid), ("anchor", A.clamp(0, 1)),
                             ("anchor_alpha", alpha[:, None].repeat(1, 3, 1, 1)),
                             ("final", v_final)):
            videos[f"{tag}_{name}"] = save_video(out / f"{tag}_{name}.mp4", frames)
        videos[f"{tag}_comparison"] = save_video(
            out / f"{tag}_comparison.mp4",
            torch.cat([v_mid, A.clamp(0, 1), v_final, gt], dim=-1))
        save_video(out / f"{tag}_first_frame.mp4", gt[:1])

    if mid_motions:
        metrics["val_vmid_camera_motion"] = float(torch.tensor(mid_motions).nanmean())
        metrics["val_final_traj_rot_err_deg"] = float(torch.tensor(rot_errs).mean())
        metrics["val_final_traj_trans_err_rel"] = float(torch.tensor(trans_errs).mean())
        metrics["val_anchor_coverage"] = float(torch.tensor(covs).mean())

    # ---------------------------------------------------------------- LOW samples
    low_motions = []
    for i, win in enumerate(fixed["low"][: args.val_low]):
        idx = win["frames"][: args.frames]
        gt = load_rgb(win["path"], idx, size=(args.width, args.height)).to(pipe.device)
        ctx = pipe.encode_text([win["caption"]])
        lat_shape = pipe.latent_shape(args.frames, args.height, args.width)
        img_lat = pipe.encode_video(gt[:1].repeat(args.frames, 1, 1, 1))
        mid_lat = pipe.differentiable_sample(img_lat, ctx, lat_shape, steps=args.val_steps,
                                             seed=args.seed, checkpoint_steps=False)
        v_mid = pipe.decode_latent(mid_lat).clamp(0, 1)
        stats, _ = vggt_camera_motion(vggt, v_mid)
        low_motions.append(stats.get("vggt_motion_score", float("nan")))
        videos[f"low{i}_comparison"] = save_video(out / f"low{i}_comparison.mp4",
                                                  torch.cat([v_mid, gt], dim=-1))
    if low_motions:
        metrics["val_low_vmid_camera_motion"] = float(torch.tensor(low_motions).nanmean())

    if wandb_run is not None:
        import wandb
        payload = dict(metrics)
        for k, p in videos.items():
            payload[f"video/{k}"] = wandb.Video(str(p), fps=8, format="mp4")
        wandb_run.log(payload, step=step)

    return metrics, out

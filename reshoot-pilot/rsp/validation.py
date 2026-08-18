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

import json
from pathlib import Path

import torch

from .camera_motion import window_motion
from .conventions import apply_pose_scale, camera_centres, geodesic_angle, invert_rigid
from .geometry import metric_to_vggt_scale, target_trajectory, to_4x4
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


def _video_indices(wins: list, n_videos: int) -> set[int]:
    """Which clips get videos: evenly spaced, and spread across every corpus present.

    Two failure modes this avoids. Taking the first N picks whatever the index happened
    to sort first -- on the v2 set that was two dashcam shots whose camera travelled 6.3
    and 5.1 scene depths, plus a pure 44-degree pan with no parallax, so every qualitative
    judgement of the run was formed on the least representative clips in it. And on a
    mixed validation set, even spacing over the concatenation would hand most or all of
    the videos to whichever corpus is listed first. Grouping by `corpus` first gives each
    an equal share, then spaces the picks within each group.
    """
    if n_videos <= 0 or not wins:
        return set()
    groups: dict = {}
    for i, w in enumerate(wins):
        groups.setdefault(w.get("corpus"), []).append(i)

    def spaced(idxs: list, n: int) -> list:
        if n >= len(idxs):
            return idxs
        if n <= 1:
            return idxs[:1]
        return [idxs[round(k * (len(idxs) - 1) / (n - 1))] for k in range(n)]

    keys = list(groups)
    per = [n_videos // len(keys) + (1 if i < n_videos % len(keys) else 0)
           for i in range(len(keys))]
    return {i for key, n in zip(keys, per) for i in spaced(groups[key], n)}


@torch.no_grad()
def run_validation(pipe, vggt, fixed, args, step: int, out_root: Path, wandb_run=None):
    """Fixed-sample qualitative + diagnostic pass. Deterministic seed, no training tensors."""
    out = Path(out_root) / f"step_{step:06d}"
    out.mkdir(parents=True, exist_ok=True)
    metrics: dict[str, float] = {}
    videos: dict[str, Path] = {}

    from .datasource import load_cameras, load_depth, load_rgb

    # ---------------------------------------------------------------- HIGH samples
    rot_errs, trans_errs, mid_motions, covs, scales = [], [], [], [], []
    # Videos go to clips spread evenly through the set, not the first few. The fixed val
    # set is in index order, and on SpatialVID that order is arbitrary with respect to
    # camera motion: the first four HIGH clips of the v2 set happened to be two dashcam
    # shots (camera displacement 6.3 and 5.1 times the scene depth, so frame 0 shares
    # almost no content with frame 16), one moderate one, and a pure 44-degree pan with
    # no parallax at all. Every qualitative judgement of the run was being formed on
    # that draw while the metrics averaged all 32.
    vid_high = _video_indices(fixed["high"][: args.val_high],
                              getattr(args, "val_videos", 4))
    for i, win in enumerate(fixed["high"][: args.val_high]):
        # A clip that fails -- unreadable frames, a degenerate VGGT reconstruction --
        # must not take the whole validation with it, and must not silently shrink the
        # set either. NaN keeps this clip at its index, so per_clip.json stays aligned
        # with every earlier step and the paired vs-step0 comparison still matches like
        # for like; the _n metric below then counts the clips that actually scored.
        try:
            idx = win["frames"][: args.frames]
            gt = load_rgb(win["path"], idx, size=(args.width, args.height)).to(pipe.device)
            E_gt, _ = load_cameras(win["path"])
            # Same per-clip scale the training step applies. dynpose poses are COLMAP-gauge;
            # without this the target camera translates 2-50x too far and the logged anchor
            # sweeps past the view it is supposed to reproduce, while training uses the
            # corrected trajectory -- i.e. validation would score a different reshoot.
            E_gt = apply_pose_scale(E_gt, float(win.get("pose_scale", 1.0)))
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
            # Same metres -> VGGT-units conversion the training step applies. Without it the
            # target camera translates by raw DynamicVerse metres in a reconstruction whose
            # unit is arbitrary -- on these clips roughly 8x too far -- so validation would
            # be scoring a different reshoot from the one being trained.
            depth_dv = load_depth(win["path"], idx).to(pipe.device)
            s_scale = metric_to_vggt_scale(pred["depth"], depth_dv)
            R_new, t_new = target_trajectory(E_gt.to(world.dtype),
                                             pred["extrinsics"].to(world.dtype),
                                             trans_scale=s_scale.to(world.dtype))
            A, alpha, _ = render_anchor(v_mid, world, R_new.to(world.dtype), t_new.to(world.dtype),
                                        pred["intrinsics"], sigma=args.sigma, radius=args.splat_radius)
            covs.append(float(alpha.mean()))
            scales.append(float(s_scale))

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

            # Metrics are computed on every clip, but videos are written only for the first
            # few. The metric wants many clips to be resolvable at all; the videos are a
            # qualitative spot-check, and writing 6 per clip per validation would grow with
            # val_high on a volume that was already at 99%.
            if i in vid_high:
                tag = f"high{i}"
                # Individual streams are written to disk for local inspection but deliberately
                # NOT added to `videos`: only that dict is uploaded to W&B, and the comparison
                # already contains all four panels side by side, so uploading the singles as
                # well would multiply stored bytes by six for no extra information.
                for name, frames in (("gt", gt), ("mid", v_mid), ("anchor", A.clamp(0, 1)),
                                     ("anchor_alpha", alpha[:, None].repeat(1, 3, 1, 1)),
                                     ("final", v_final)):
                    save_video(out / f"{tag}_{name}.mp4", frames)
                save_video(out / f"{tag}_first_frame.mp4", gt[:1])
                videos[f"{tag}_comparison"] = save_video(
                    out / f"{tag}_comparison.mp4",
                    torch.cat([v_mid, A.clamp(0, 1), v_final, gt], dim=-1))
        except Exception as e:                   # noqa: BLE001 - diagnostic, never fatal
            print(f"  [val] clip {i} ({win['path']}) failed: {e!r}", flush=True)
            for acc in (rot_errs, trans_errs, mid_motions, covs, scales):
                acc.append(float("nan"))

    if mid_motions:
        r = torch.tensor(rot_errs)
        ok = torch.isfinite(r)                   # NaN marks a clip that failed above
        metrics["val_vmid_camera_motion"] = float(torch.tensor(mid_motions).nanmean())
        metrics["val_final_traj_rot_err_deg"] = float(r[ok].mean()) if int(ok.sum()) else float("nan")
        # The selection metric is a mean over args.val_high clips. On the first SpatialVID
        # run that was 4, and the resulting series swung 3.00-8.52 deg with no trend --
        # both extremes are what 18 draws from that spread produce, so best.pt was chosen
        # on noise. Reporting the standard error alongside the mean makes the resolution
        # of the metric visible at a glance instead of inferrable only in hindsight.
        metrics["val_final_traj_rot_err_deg_sem"] = (
            float(r[ok].std(unbiased=True) / (int(ok.sum()) ** 0.5)) if int(ok.sum()) > 1 else 0.0)
        # Reads as a constant --val-high on a healthy run, which is the point: it is the
        # denominator the sem was divided by, so a sem that tightens because clips dropped
        # out cannot be mistaken for one that tightened because the estimate improved.
        metrics["val_final_traj_rot_err_deg_n"] = float(int(ok.sum()))
        metrics["val_final_traj_trans_err_rel"] = float(torch.tensor(trans_errs).nanmean())
        metrics["val_anchor_coverage"] = float(torch.tensor(covs).nanmean())
        metrics["val_metric_scale"] = float(torch.tensor(scales).nanmean())
        # per-clip values, so a single pathological clip can be identified rather than
        # silently moving the mean by 1/n
        (out / "per_clip.json").write_text(json.dumps(
            {"rot_err_deg": rot_errs, "trans_err_rel": trans_errs,
             "coverage": covs, "metric_scale": scales}, indent=1))

        # Paired comparison against the step-0 baseline. The validation set is frozen, so
        # between-clip difficulty is a constant that cancels when the same clips are
        # differenced -- and it is the dominant variance. Measured at optimizer step 100:
        # unpaired sem 1.68 deg (a -0.28 deg move reads as pure noise) versus paired sem
        # 0.091 deg (t = -3.07, a real improvement). Reporting only the unpaired mean
        # hides exactly the effect this run exists to detect.
        base = Path(out_root) / "step_000000" / "per_clip.json"
        if base.is_file() and out.name != "step_000000":
            try:
                b = json.loads(base.read_text())
                for key, now in (("rot_err_deg", rot_errs), ("trans_err_rel", trans_errs)):
                    ref = b.get(key, [])
                    if len(ref) != len(now) or len(now) < 2:
                        continue
                    d = torch.tensor([q - p for p, q in zip(ref, now)], dtype=torch.float64)
                    metrics[f"val_{key}_vs_step0"] = float(d.mean())
                    metrics[f"val_{key}_vs_step0_sem"] = float(
                        d.std(unbiased=True) / (d.numel() ** 0.5))
            except Exception:                    # a missing/short baseline must not break validation
                pass

    # ---------------------------------------------------------------- LOW samples
    low_motions = []
    vid_low = _video_indices(fixed["low"][: args.val_low],
                             getattr(args, "val_videos", 4))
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
        if i in vid_low:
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

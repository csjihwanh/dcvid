"""Is the warp actually calibrated to the video it renders?

The decisive test is an identity reshoot. If the target trajectory is set to VGGT's own
cameras (E'_t = E_t^VGGT, zero relative motion), then unprojecting a frame and splatting
it straight back into the camera it came from must reproduce that frame. Whatever error
remains is not camera motion -- it is calibration, resolution mismatch, or renderer bias.

Checks, in order of how badly each would corrupt the anchor:

  1. resolution  -- does VGGT's depth/intrinsic grid match the RGB grid we splat colours
                    from? A silent internal resize makes points and colours describe
                    different pixels.
  2. principal   -- is (cx,cy) near the centre of the grid the intrinsics are meant for?
     point         An intrinsic matrix for a different resolution shows up here first.
  3. identity    -- per-frame PSNR of splat(frame -> its own camera) against the frame.
     reshoot
  4. frame-0     -- the section 10 guarantee, re-checked on real data.
     retarget

    CUDA_VISIBLE_DEVICES=4 python scripts/check_calibration.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rsp.dynamicverse import load_cameras, load_depth, load_rgb  # noqa: E402
from rsp.conventions import apply_pose_scale  # noqa: E402
from rsp.geometry import FrozenVGGT, metric_to_vggt_scale, target_trajectory  # noqa: E402
from rsp.validation import trajectory_error  # noqa: E402
from rsp.geometry import to_4x4  # noqa: E402
from rsp.video_io import save_video  # noqa: E402
from rsp.warp import render_anchor, unproject_to_world  # noqa: E402


def psnr(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor | None = None) -> float:
    err = (a.float() - b.float()) ** 2
    if mask is not None:
        m = mask.float().unsqueeze(1).expand_as(err)
        denom = m.sum().clamp(min=1)
        mse = float((err * m).sum() / denom)
    else:
        mse = float(err.mean())
    return float("inf") if mse <= 1e-12 else 10.0 * torch.log10(torch.tensor(1.0 / mse)).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path,
                    default=Path("/home/jovyan/data-1/csjihwanh/reshoot-pilot/data_index/high_camera_val.json"))
    ap.add_argument("--num-clips", type=int, default=4)
    ap.add_argument("--frames", type=int, default=17)
    ap.add_argument("--height", type=int, default=224)
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--sigma", type=float, default=1.1)
    ap.add_argument("--splat-radius", type=int, default=2)
    ap.add_argument("--out", type=Path,
                    default=Path("/home/jovyan/data-1/csjihwanh/reshoot-pilot/outputs/calibration"))
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    dev = "cuda"

    windows = json.loads(args.index.read_text())
    vggt = FrozenVGGT(device=dev)
    report = {"clips": []}

    print("=" * 104)
    print("warp calibration check -- identity reshoot on REAL video (no Wan in the loop)")
    print("=" * 104)

    for n in range(min(args.num_clips, len(windows))):
        win = windows[n * max(1, len(windows) // args.num_clips)]
        idx = win["frames"][: args.frames]
        gt = load_rgb(win["path"], idx, size=(args.width, args.height)).to(dev)

        pred = vggt(gt)
        depth, extr, intr = pred["depth"], pred["extrinsics"], pred["intrinsics"]

        Hc, Wc = gt.shape[-2:]
        Hd, Wd = depth.shape[-2:]
        Hi, Wi = pred["images"].shape[-2:]
        fx, fy = float(intr[0, 0, 0]), float(intr[0, 1, 1])
        cx, cy = float(intr[0, 0, 2]), float(intr[0, 1, 2])

        print(f"\n--- {win['clip_id']} ---")
        print(f"  rgb grid (colours)      {Hc} x {Wc}")
        print(f"  vggt images grid        {Hi} x {Wi}")
        print(f"  vggt depth grid         {Hd} x {Wd}")
        res_ok = (Hd, Wd) == (Hc, Wc)
        print(f"  depth grid == rgb grid  {res_ok}" + ("" if res_ok else "   <-- MISMATCH"))
        print(f"  intrinsics  fx {fx:8.2f}  fy {fy:8.2f}  cx {cx:8.2f}  cy {cy:8.2f}")
        print(f"  expected principal pt   cx~{Wd/2:.1f}  cy~{Hd/2:.1f}   "
              f"(offset {abs(cx-Wd/2):.1f}, {abs(cy-Hd/2):.1f} px)")

        world = unproject_to_world(depth, extr, intr)

        # ---- 1. identity reshoot: target camera == the camera each frame came from
        R_id, t_id = extr[:, :3, :3].contiguous(), extr[:, :3, 3].contiguous()
        A_id, alpha_id, _ = render_anchor(gt, world, R_id.to(world.dtype), t_id.to(world.dtype),
                                          intr, sigma=args.sigma, radius=args.splat_radius)
        cov_id = float(alpha_id.mean())
        p_all = psnr(A_id, gt)
        p_cov = psnr(A_id, gt, mask=(alpha_id > 0.5))

        # ---- 2. the real target trajectory, for comparison
        E_gt, _ = load_cameras(win["path"])
        E_gt = apply_pose_scale(E_gt, float(win.get("pose_scale", 1.0)))
        E_gt = E_gt[idx].to(dev)
        depth_dv = load_depth(win["path"], idx).to(dev)
        s_scale = metric_to_vggt_scale(depth, depth_dv)
        R_new, t_new = target_trajectory(E_gt.to(world.dtype), extr.to(world.dtype),
                                         trans_scale=s_scale.to(world.dtype))
        A_tg, alpha_tg, _ = render_anchor(gt, world, R_new.to(world.dtype), t_new.to(world.dtype),
                                          intr, sigma=args.sigma, radius=args.splat_radius)

        d0_R = float((R_new[0] - extr[0, :3, :3]).abs().max())
        d0_t = float((t_new[0] - extr[0, :3, 3]).abs().max())
        # frame 0 of the target IS the frame-0 VGGT camera, so its anchor should match
        p_frame0 = psnr(A_tg[:1], gt[:1], mask=(alpha_tg[:1] > 0.5))

        print(f"  identity reshoot        PSNR {p_all:6.2f} dB all px | "
              f"{p_cov:6.2f} dB where covered | coverage {cov_id*100:.1f}%")
        print(f"  frame-0 retarget        dR {d0_R:.2e}  dt {d0_t:.2e}  "
              f"PSNR {p_frame0:6.2f} dB (covered)")
        print(f"  target-traj coverage    {float(alpha_tg.mean())*100:.1f}%   "
              f"metric->vggt scale {float(s_scale):.4f}")

        # ---- 3. does the ANCHOR actually realise the requested camera motion?
        # This isolates the renderer from the generator: re-run VGGT on the warped video
        # and compare its trajectory to the target the warp was asked to produce. If the
        # metric->VGGT scale is wrong, the anchor translates by the wrong distance and
        # this is where it shows, even though the intrinsics are perfect.
        E_target = to_4x4(torch.cat([R_new, t_new[:, :, None]], dim=-1))
        pred_a = vggt(A_tg.clamp(0, 1))
        err_a = trajectory_error(to_4x4(pred_a["extrinsics"]).double().cpu(),
                                 E_target.double().cpu())
        # and the same measurement on the SOURCE video, as the noise floor of the metric
        err_src = trajectory_error(to_4x4(extr).double().cpu(),
                                   E_target.double().cpu())
        print(f"  anchor vs target traj   rot {err_a['traj_rot_err_deg_mean']:6.2f} deg  "
              f"trans {err_a['traj_trans_err_rel']:.3f} rel  "
              f"(recovered scale {err_a['traj_scale_factor']:.3f})")
        print(f"  source vs target traj   rot {err_src['traj_rot_err_deg_mean']:6.2f} deg  "
              f"trans {err_src['traj_trans_err_rel']:.3f} rel   <- how much motion was asked for")

        save_video(out / f"{n}_identity_vs_gt.mp4", torch.cat([gt, A_id, A_tg], dim=-1))
        report["clips"].append({
            "clip_id": win["clip_id"],
            "rgb_hw": [Hc, Wc], "vggt_images_hw": [Hi, Wi], "depth_hw": [Hd, Wd],
            "depth_grid_matches_rgb": bool(res_ok),
            "fx": fx, "fy": fy, "cx": cx, "cy": cy,
            "cx_offset_px": abs(cx - Wd / 2), "cy_offset_px": abs(cy - Hd / 2),
            "identity_psnr_all": p_all, "identity_psnr_covered": p_cov,
            "identity_coverage": cov_id,
            "frame0_dR": d0_R, "frame0_dt": d0_t, "frame0_psnr_covered": p_frame0,
            "target_coverage": float(alpha_tg.mean()), "metric_scale": float(s_scale),
            "anchor_vs_target": err_a, "source_vs_target": err_src,
        })

    (out / "calibration_report.json").write_text(json.dumps(report, indent=2))
    cs = report["clips"]
    print(f"\n{'-'*104}\nsummary over {len(cs)} clips\n{'-'*104}")
    print(f"  depth grid matches rgb grid : {all(c['depth_grid_matches_rgb'] for c in cs)}")
    print(f"  mean identity PSNR (covered): "
          f"{sum(c['identity_psnr_covered'] for c in cs)/len(cs):.2f} dB")
    print(f"  mean principal-point offset : "
          f"{sum(c['cx_offset_px'] for c in cs)/len(cs):.2f}, "
          f"{sum(c['cy_offset_px'] for c in cs)/len(cs):.2f} px")
    print(f"  anchor->target rot err      : "
          f"{sum(c['anchor_vs_target']['traj_rot_err_deg_mean'] for c in cs)/len(cs):.2f} deg")
    print(f"  requested motion (src->tgt) : "
          f"{sum(c['source_vs_target']['traj_rot_err_deg_mean'] for c in cs)/len(cs):.2f} deg")
    print(f"  metric scale range          : "
          f"{min(c['metric_scale'] for c in cs):.3f} .. {max(c['metric_scale'] for c in cs):.3f}")
    print(f"\nvideos (gt | identity reshoot | target reshoot): {out}")
    print(f"report: {out / 'calibration_report.json'}")


if __name__ == "__main__":
    main()

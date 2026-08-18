#!/usr/bin/env python
"""What does raising --mid-steps cost a HIGH training step?

--mid-steps controls the ONLY sampler in the training loop: high_step() builds V_mid with
differentiable_sample(steps=a.mid_steps) and the gradient runs back through every step via
torch.utils.checkpoint. low_step() has no sampler at all -- it is a single-sigma flow loss
on the ground-truth latent -- so nothing there scales with this.

Checkpointing means each step stores only its input latent but recomputes its whole graph
in the backward pass, so the wall-clock is roughly linear in steps while memory grows only
by one latent per step. This measures both, at the real training resolution and with a
real backward, so the choice is made on numbers instead of on that argument.

  CUDA_VISIBLE_DEVICES=4 python scripts/probe_mid_steps_cost.py --steps 2 4 8 16
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rsp.conventions import apply_pose_scale  # noqa: E402
from rsp.datasource import load_cameras, load_depth, load_rgb  # noqa: E402
from rsp.geometry import FrozenVGGT, metric_to_vggt_scale, target_trajectory  # noqa: E402
from rsp.pipeline import ReshootPipeline  # noqa: E402
from rsp.warp import render_anchor, unproject_to_world  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-dir", type=Path, default=ROOT / "configs_spatialvid_v2")
    ap.add_argument("--steps", type=int, nargs="+", default=[2, 4, 8, 16])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--frames", type=int, default=17)
    ap.add_argument("--height", type=int, default=224)
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--sigma", type=float, default=1.1)
    ap.add_argument("--splat-radius", type=int, default=2)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--adapter-depth", type=int, default=1)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "probe_mid_steps.json")
    a = ap.parse_args()

    dev = "cuda:0"
    pipe = ReshootPipeline(device=dev, lora_rank=a.lora_rank, adapter_depth=a.adapter_depth)
    vggt = FrozenVGGT(device=dev)
    params = pipe.trainable_parameters()

    fixed = json.loads((a.config_dir / "fixed_validation_samples.json").read_text())
    win = fixed["high"][0]
    idx = win["frames"][: a.frames]
    gt = load_rgb(win["path"], idx, size=(a.width, a.height)).to(dev)
    E_gt = apply_pose_scale(load_cameras(win["path"])[0],
                            float(win.get("pose_scale", 1.0)))[idx].to(dev)
    depth_dv = load_depth(win["path"], idx).to(dev)
    ctx = pipe.encode_text([win["caption"]])
    lat_shape = pipe.latent_shape(a.frames, a.height, a.width)

    rows = []
    for n in a.steps:
        times = []
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        for r in range(a.repeats):
            for p in params:
                p.grad = None
            torch.cuda.synchronize()
            t0 = time.perf_counter()

            img_lat = pipe.encode_video(gt[:1].repeat(a.frames, 1, 1, 1)).detach()
            mid_lat = pipe.differentiable_sample(img_lat, ctx, lat_shape, steps=n, seed=0)
            v_mid = pipe.decode_latent(mid_lat)
            pred = vggt(v_mid)
            world = unproject_to_world(pred["depth"], pred["extrinsics"], pred["intrinsics"])
            s = metric_to_vggt_scale(pred["depth"], depth_dv)
            R_n, t_n = target_trajectory(E_gt.to(world.dtype),
                                         pred["extrinsics"].to(world.dtype),
                                         trans_scale=s.to(world.dtype))
            A, alpha, _ = render_anchor(v_mid, world, R_n.to(world.dtype), t_n.to(world.dtype),
                                        pred["intrinsics"], sigma=a.sigma, radius=a.splat_radius)
            z_a = pipe.encode_video(A.clamp(0, 1))
            a_lat = F.interpolate(alpha[None, None].float(), size=tuple(z_a.shape[-3:]),
                                  mode="trilinear", align_corners=False)[0]
            gt_lat = pipe.encode_video(gt).detach()
            loss, _ = pipe.flow_loss(gt_lat, ctx, seed=0, anchor=z_a[None],
                                     anchor_alpha=a_lat[None])
            loss.backward()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)

        peak = torch.cuda.max_memory_allocated() / 2**30
        row = {"mid_steps": n, "sec_per_high_step": min(times),
               "peak_gb": peak, "times": times}
        rows.append(row)
        print(json.dumps(row), flush=True)

    base = rows[0]
    print(f"\n{'mid_steps':>9} {'sec/HIGH step':>14} {'vs 2':>7} {'peak GB':>9} {'headroom of 183GB':>18}")
    for r in rows:
        print(f"{r['mid_steps']:>9} {r['sec_per_high_step']:>14.2f} "
              f"{r['sec_per_high_step']/base['sec_per_high_step']:>6.2f}x "
              f"{r['peak_gb']:>9.1f} {183 - r['peak_gb']:>17.1f}")
    a.out.write_text(json.dumps(rows, indent=1))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()

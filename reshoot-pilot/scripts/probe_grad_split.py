#!/usr/bin/env python
"""How much of dL_final/dLoRA arrives through the sampler, and does it agree with the rest?

Today one LoRA serves both roles: Role A generates V_mid, Role B reconstructs V_final from
the anchor. dL_final/dLoRA therefore has two summands,

    g_direct   the Role B forward -- the anchor-conditioned reconstruction itself
    g_sampler  the long path back through render_anchor -> VGGT -> V_mid -> N Euler steps

and the same parameters absorb both. Splitting the LoRA in two (one per role) only makes
sense if these are worth separating, and the two numbers that decide it are:

    |g_sampler| / |g_direct|   -- if the sampler term is tiny, a separate LoRA_mid would be
                                  starved: it would train on the LOW loss alone, and V_mid
                                  would never learn to serve the reshoot.
    cos(g_sampler, g_direct)   -- if negative, the two roles are actively pulling the shared
                                  parameters apart and sharing them costs both.

Isolating them needs no new autograd machinery: run the HIGH step once with the full graph
for g_total, once with v_mid detached before VGGT for g_direct, then g_sampler = g_total -
g_direct. Detaching removes exactly the sampler path and leaves Role B untouched, so the
subtraction is exact rather than an approximation.

  CUDA_VISIBLE_DEVICES=4 python scripts/probe_grad_split.py --n-clips 6
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rsp.conventions import apply_pose_scale  # noqa: E402
from rsp.datasource import load_cameras, load_depth, load_rgb  # noqa: E402
from rsp.geometry import FrozenVGGT, metric_to_vggt_scale, target_trajectory  # noqa: E402
from rsp.pipeline import ReshootPipeline  # noqa: E402
from rsp.wan_backbone import lora_parameters  # noqa: E402
from rsp.warp import render_anchor, unproject_to_world  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def flat_grad(params) -> torch.Tensor:
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                      for p in params]).double()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-dir", type=Path, default=ROOT / "configs_spatialvid_v2")
    ap.add_argument("--ckpt", type=Path,
                    default=ROOT / "outputs" / "setting2_spatialvid_v2" / "ckpt" / "last.pt")
    ap.add_argument("--n-clips", type=int, default=6)
    ap.add_argument("--mid-steps", type=int, default=2)
    ap.add_argument("--frames", type=int, default=17)
    ap.add_argument("--height", type=int, default=224)
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--sigma", type=float, default=1.1)
    ap.add_argument("--splat-radius", type=int, default=2)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--adapter-depth", type=int, default=1)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "probe_grad_split.json")
    a = ap.parse_args()

    dev = "cuda:0"
    pipe = ReshootPipeline(device=dev, lora_rank=a.lora_rank, adapter_depth=a.adapter_depth)
    vggt = FrozenVGGT(device=dev)
    if a.ckpt.is_file():
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        pipe.model.load_state_dict(ck["lora"], strict=False)
        pipe.adapter.load_state_dict(ck["adapter"])
        print(f"loaded {a.ckpt} (step {ck.get('step')})", flush=True)

    rep = pipe.parameter_report()
    print("\nparameter report:")
    for k, v in rep.items():
        print(f"  {k:32s} {v:,.4g}" if isinstance(v, float) else f"  {k:32s} {v:,}")

    lora = lora_parameters(pipe.model)
    fixed = json.loads((a.config_dir / "fixed_validation_samples.json").read_text())

    def high_step(win, seed, detach_mid: bool):
        idx = win["frames"][: a.frames]
        gt = load_rgb(win["path"], idx, size=(a.width, a.height)).to(dev)
        E_gt = apply_pose_scale(load_cameras(win["path"])[0],
                                float(win.get("pose_scale", 1.0)))[idx].to(dev)
        depth_dv = load_depth(win["path"], idx).to(dev)
        ctx = pipe.encode_text([win["caption"]])
        lat_shape = pipe.latent_shape(a.frames, a.height, a.width)

        img_lat = pipe.encode_video(gt[:1].repeat(a.frames, 1, 1, 1)).detach()
        mid_lat = pipe.differentiable_sample(img_lat, ctx, lat_shape,
                                             steps=a.mid_steps, seed=seed)
        v_mid = pipe.decode_latent(mid_lat)
        # the ONLY difference between the two runs: cutting here removes the sampler path
        # and leaves the Role B forward, and everything feeding it, bit-identical
        v_geo = v_mid.detach() if detach_mid else v_mid

        pred = vggt(v_geo)
        world = unproject_to_world(pred["depth"], pred["extrinsics"], pred["intrinsics"])
        s = metric_to_vggt_scale(pred["depth"], depth_dv)
        R_n, t_n = target_trajectory(E_gt.to(world.dtype), pred["extrinsics"].to(world.dtype),
                                     trans_scale=s.to(world.dtype))
        A, alpha, _ = render_anchor(v_geo, world, R_n.to(world.dtype), t_n.to(world.dtype),
                                    pred["intrinsics"], sigma=a.sigma, radius=a.splat_radius)
        z_a = pipe.encode_video(A.clamp(0, 1))
        a_lat = F.interpolate(alpha[None, None].float(), size=tuple(z_a.shape[-3:]),
                              mode="trilinear", align_corners=False)[0]
        gt_lat = pipe.encode_video(gt).detach()
        loss, _ = pipe.flow_loss(gt_lat, ctx, seed=seed, anchor=z_a[None],
                                 anchor_alpha=a_lat[None])
        return loss

    rows = []
    for i, win in enumerate(fixed["high"][: a.n_clips]):
        seed = 1000 + i
        grads = {}
        for name, detach in (("total", False), ("direct", True)):
            for p in lora:
                p.grad = None
            high_step(win, seed, detach).backward()
            grads[name] = flat_grad(lora)
        g_tot, g_dir = grads["total"], grads["direct"]
        g_smp = g_tot - g_dir
        nd, ns = float(g_dir.norm()), float(g_smp.norm())
        cos = float(torch.dot(g_dir, g_smp) / (g_dir.norm() * g_smp.norm()).clamp_min(1e-30))
        row = {"clip": i, "path": win["path"], "norm_direct": nd, "norm_sampler": ns,
               "ratio_sampler_over_direct": ns / max(nd, 1e-30), "cosine": cos,
               "norm_total": float(g_tot.norm())}
        rows.append(row)
        print(json.dumps(row), flush=True)

    n = len(rows)
    med = lambda k: sorted(r[k] for r in rows)[n // 2]                      # noqa: E731
    print(f"\nmedian over {n} clips")
    print(f"  |g_direct|                 {med('norm_direct'):.5g}")
    print(f"  |g_sampler|                {med('norm_sampler'):.5g}")
    print(f"  |g_sampler| / |g_direct|   {med('ratio_sampler_over_direct'):.4f}")
    print(f"  cos(g_direct, g_sampler)   {med('cosine'):+.4f}")
    a.out.write_text(json.dumps({"parameter_report": rep, "rows": rows}, indent=1))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()

"""Stages D and E: build the anchor, then verify the full gradient chain (sections 12, 14).

    CUDA_VISIBLE_DEVICES=0 python scripts/test_stage_de.py

Forward:  (I_0,c) -> Wan(LoRA) -> V_mid -> VGGT-Omega -> (D,E,K) -> retarget(C_GT)
          -> differentiable soft splat -> A, alpha -> VAE -> adapter -> Wan -> L_final

Success condition (section 14):  dL_final/dV_mid != 0  AND  |grad LoRA| > 0.
The detached-anchor ablation re-runs with A.detach() -- if the first-Wan gradient does
not collapse, we were measuring a shortcut rather than the geometry path.

Resolution note: 224x448 is the smallest size satisfying both constraints at once --
Wan's VAE stride of 16 and VGGT's patch size of 14 (224 = 16*14 = 14*16, 448 = 16*28 = 14*32).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rsp.dynamicverse import load_cameras, load_depth, load_rgb  # noqa: E402
from rsp.geometry import FrozenVGGT, metric_to_vggt_scale, target_trajectory  # noqa: E402
from rsp.pipeline import ReshootPipeline  # noqa: E402
from rsp.warp import render_anchor, unproject_to_world  # noqa: E402
from rsp.wan_backbone import lora_parameters  # noqa: E402


def gstat(name, tensor, grad=None):
    g = grad if grad is not None else getattr(tensor, "grad", None)
    rec = {"name": name,
           "shape": list(tensor.shape) if torch.is_tensor(tensor) else None,
           "requires_grad": bool(tensor.requires_grad) if torch.is_tensor(tensor) else None}
    if g is None:
        rec.update(status="NO GRAD")
        return rec
    g = g.float()
    finite = bool(torch.isfinite(g).all())
    nz = float((g != 0).float().mean()) * 100
    rec.update(status="ok" if (finite and nz > 0) else ("NON-FINITE" if not finite else "ALL ZERO"),
               absmean=g.abs().mean().item(), absmax=g.abs().max().item(),
               norm=g.norm().item(), nonzero_pct=nz,
               finite_pct=float(torch.isfinite(g).float().mean()) * 100)
    return rec


def show(r):
    if r.get("status") == "NO GRAD":
        print(f"  {r['name']:<34} NO GRAD")
        return
    print(f"  {r['name']:<34} {str(tuple(r['shape'] or ())):<18} "
          f"|mean| {r['absmean']:.3e}  |max| {r['absmax']:.3e}  norm {r['norm']:.3e}  "
          f"nz {r['nonzero_pct']:6.2f}%  finite {r['finite_pct']:.0f}%  [{r['status']}]")


def save_video(path, frames, fps=8, repeat=3):
    """frames (S,3,H,W) in [0,1]. Encoding is outside the graph on purpose."""
    import cv2
    import numpy as np
    a = (frames.detach().float().clamp(0, 1).permute(0, 2, 3, 1) * 255).to(torch.uint8).cpu().numpy()
    S, H, W, _ = a.shape
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for i in range(S):
        for _ in range(repeat):
            vw.write(a[i][:, :, ::-1])
    vw.release()
    return np.asarray(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path,
                    default=Path("/home/jovyan/data-1/csjihwanh/reshoot-pilot/data_index/high_camera_val.json"))
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--frames", type=int, default=17)
    ap.add_argument("--height", type=int, default=224)
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--mid-steps", type=int, default=2)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--sigma", type=float, default=1.1)
    ap.add_argument("--splat-radius", type=int, default=2)
    ap.add_argument("--min-coverage", type=float, default=0.25)
    ap.add_argument("--out", type=Path,
                    default=Path("/home/jovyan/data-1/csjihwanh/reshoot-pilot/outputs/stage_de"))
    ap.add_argument("--skip-backward", action="store_true")
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    print("=" * 104)
    print("Stage D/E -- anchor construction and full-chain gradient verification")
    print("=" * 104)

    windows = json.loads(args.index.read_text())
    assert windows, f"empty index {args.index}"
    win = windows[args.sample % len(windows)]
    print(f"\nclip {win['clip_id']}  start {win['start']}  "
          f"motion_score {win['motion_score']:.4f}  d_rot {win['d_rot_deg']:.3f} deg/f")
    print(f"caption: {win['caption'][:120]}")

    idx = win["frames"][: args.frames]
    gt = load_rgb(win["path"], idx, size=(args.width, args.height)).cuda()
    E_gt, _K_gt = load_cameras(win["path"])
    E_gt = E_gt[idx].cuda()

    pipe = ReshootPipeline(lora_rank=args.lora_rank)
    vggt = FrozenVGGT()
    print(f"\nVGGT-Omega params {vggt.n_params/1e9:.2f}B  trainable {vggt.n_trainable} (must be 0)")

    ctx = pipe.encode_text([win["caption"]])
    lat_shape = pipe.latent_shape(args.frames, args.height, args.width)

    torch.cuda.reset_peak_memory_stats()

    # ---- Role A: differentiable V_mid ------------------------------------------------
    img_lat = pipe.encode_video(gt[:1].repeat(args.frames, 1, 1, 1)).detach()
    mid_lat = pipe.differentiable_sample(img_lat, ctx, lat_shape, steps=args.mid_steps)
    mid_lat.retain_grad()                      # section 14: first Wan output latent
    v_mid = pipe.decode_latent(mid_lat)
    v_mid.retain_grad()
    print(f"\nV_mid {tuple(v_mid.shape)}  grad_fn={type(v_mid.grad_fn).__name__}")

    # ---- VGGT (frozen params, NOT no_grad) -------------------------------------------
    pred = vggt(v_mid)
    depth, extr, intr = pred["depth"], pred["extrinsics"], pred["intrinsics"]
    for t in (depth, extr, pred["pose_enc"]):
        t.retain_grad()
    print(f"depth {tuple(depth.shape)}  extrinsics {tuple(extr.shape)}  "
          f"depth range {depth.min().item():.3f}..{depth.max().item():.3f}")

    world = unproject_to_world(depth, extr, intr)
    world.retain_grad()

    # ---- retarget the GT trajectory into VGGT's frame (section 10) -------------------
    depth_dv = load_depth(win["path"], idx).cuda()
    s_scale = metric_to_vggt_scale(depth, depth_dv)
    R_new, t_new = target_trajectory(E_gt.to(world.dtype), extr.to(world.dtype),
                                     trans_scale=s_scale.to(world.dtype))
    R_new, t_new = R_new.to(world.dtype), t_new.to(world.dtype)
    print(f"metric->VGGT translation scale s = {float(s_scale.detach()):.4f} "
          f"(median depth: VGGT {float(depth.detach().median()):.3f} / DV {float(depth_dv.median()):.3f} m)")
    d0_R = (R_new[0] - extr[0, :3, :3]).abs().max().item()
    d0_t = (t_new[0] - extr[0, :3, 3]).abs().max().item()
    print(f"retarget: frame-0 identity check  dR {d0_R:.2e}  dt {d0_t:.2e}  (must be ~0)")

    # ---- differentiable warp -> anchor -----------------------------------------------
    A, alpha, uvs = render_anchor(v_mid, world, R_new, t_new, intr,
                                  sigma=args.sigma, radius=args.splat_radius)
    A.retain_grad()
    alpha.retain_grad()
    coverage = float(alpha.mean())
    print(f"anchor A {tuple(A.shape)}  alpha {tuple(alpha.shape)}  "
          f"mean coverage {coverage*100:.1f}%  (min required {args.min_coverage*100:.0f}%)")

    # ---- Stage D artifacts ------------------------------------------------------------
    save_video(out / "gt.mp4", gt)
    save_video(out / "mid.mp4", v_mid)
    save_video(out / "anchor.mp4", A)
    save_video(out / "anchor_alpha.mp4", alpha[:, None].repeat(1, 3, 1, 1))
    save_video(out / "comparison.mp4", torch.cat([v_mid, A, gt], dim=-1))
    print(f"videos written to {out}")

    if args.skip_backward:
        print("\n--skip-backward: Stage D artifacts only")
        return 0

    # ---- Role B: completion loss on the HIGH-camera GT --------------------------------
    z_a = pipe.encode_video(A.clamp(0, 1))
    z_a.retain_grad()
    a_lat = F.interpolate(alpha[None, None].float(), size=tuple(z_a.shape[-3:]),
                          mode="trilinear", align_corners=False)[0]
    gt_lat = pipe.encode_video(gt).detach()

    h_a_holder = {}
    def _cap(_m, _i, out):
        h_a_holder["h"] = out
        if out.requires_grad:
            out.retain_grad()
        return out
    cap = pipe.adapter.proj.register_forward_hook(_cap)
    loss, meta = pipe.flow_loss(gt_lat, ctx, seed=0, anchor=z_a[None], anchor_alpha=a_lat[None])
    cap.remove()
    print(f"\nL_final {loss.item():.6f}   (sigma {meta['sigma']:.3f})")

    for p in pipe.trainable_parameters():
        p.grad = None
    loss.backward(retain_graph=True)   # three attribution re-runs still need this graph
    peak = torch.cuda.max_memory_allocated() / 1e9

    lp = lora_parameters(pipe.model)
    lg = torch.cat([p.grad.flatten() for p in lp if p.grad is not None])
    ap_ = list(pipe.adapter.parameters())
    agr = torch.cat([p.grad.flatten() for p in ap_ if p.grad is not None]) if any(
        p.grad is not None for p in ap_) else None
    uv_grad = torch.cat([u.grad for u in uvs if u.grad is not None]) if any(
        u.grad is not None for u in uvs) else None

    recs = [
        gstat("dL/d h_A (cond. embedding)", h_a_holder.get("h")) if "h" in h_a_holder
        else {"name": "dL/d h_A (cond. embedding)", "status": "NO GRAD"},
        gstat("dL/d z_A (anchor latent)", z_a),
        gstat("dL/d A (anchor RGB)", A),
        gstat("dL/d alpha (coverage)", alpha),
        gstat("dL/d projected uv", uvs[0], uv_grad),
        gstat("dL/d world points", world),
        gstat("dL/d VGGT depth", depth),
        gstat("dL/d VGGT pose_enc", pred["pose_enc"]),
        gstat("dL/d V_mid  <-- MILESTONE", v_mid),
        gstat("dL/d first-Wan output latent", mid_lat),
        gstat("dL/d LoRA (shared)", lp[0], lg),
        gstat("dL/d adapter", ap_[0], agr),
    ]
    print(f"\n{'-'*104}\ngradient statistics (single backward from L_final)\n{'-'*104}")
    for r in recs:
        show(r)

    by_name = {r["name"]: r for r in recs}
    v_mid_rec = by_name["dL/d V_mid  <-- MILESTONE"]
    lora_rec = by_name["dL/d LoRA (shared)"]
    v_mid_ok = v_mid_rec["status"] == "ok"
    lora_ok = lora_rec["status"] == "ok"
    v_mid_norm = v_mid_rec.get("norm", 0.0)

    # ---- path attribution ----------------------------------------------------------------
    # A.detach() cuts BOTH routes from V_mid into the anchor at once:
    #   colour   V_mid -> RGB values carried by the splat weights -> A
    #   geometry V_mid -> VGGT -> depth/pose -> projected coords -> A
    # So it shows the loss reaches V_mid through the anchor, but not that it reaches it
    # through the reconstruction. The decisive run is detach_colors: with the trivial RGB
    # copy removed, any surviving dL/dV_mid can only have travelled through VGGT.
    def rerun(**kw):
        v_mid.grad = None
        for q in pipe.trainable_parameters():
            q.grad = None
        A2, alpha2, _ = render_anchor(v_mid, world, R_new, t_new, intr,
                                      sigma=args.sigma, radius=args.splat_radius, **kw)
        z2 = pipe.encode_video(A2.clamp(0, 1))
        a2 = F.interpolate(alpha2[None, None].float(), size=tuple(z2.shape[-3:]),
                           mode="trilinear", align_corners=False)[0]
        l2, _ = pipe.flow_loss(gt_lat, ctx, seed=0, anchor=z2[None], anchor_alpha=a2[None])
        l2.backward(retain_graph=True)
        return gstat("dL/d V_mid", v_mid)

    print(f"\n{'-'*104}\npath attribution (each re-runs forward+backward)\n{'-'*104}")
    r_geom = rerun(detach_colors=True)
    print("  colours detached (GEOMETRY path only)")
    show(r_geom)
    r_col = rerun(detach_geometry=True)
    print("  geometry detached (COLOUR path only)")
    show(r_col)
    geom_norm = r_geom.get("norm", 0.0) if r_geom["status"] != "NO GRAD" else 0.0
    col_norm = r_col.get("norm", 0.0) if r_col["status"] != "NO GRAD" else 0.0
    geometry_mediated = bool(geom_norm > 0 and r_geom["status"] == "ok")
    print(f"\n  geometry-only |dL/dV_mid| : {geom_norm:.6e}   <- must be > 0")
    print(f"  colour-only   |dL/dV_mid| : {col_norm:.6e}")
    print(f"  gradient is geometry-mediated : {geometry_mediated}")

    # ---- ablation: detach the anchor ---------------------------------------------------
    print(f"\n{'-'*104}\nablation: A.detach() before the completion stage\n{'-'*104}")
    v_mid.grad = None
    for p in pipe.trainable_parameters():
        p.grad = None
    z_a_det = pipe.encode_video(A.detach().clamp(0, 1))
    loss_det, _ = pipe.flow_loss(gt_lat, ctx, seed=0, anchor=z_a_det[None], anchor_alpha=a_lat.detach()[None])
    loss_det.backward()
    r_det = gstat("dL/d V_mid (anchor detached)", v_mid)
    show(r_det)
    det_norm = r_det.get("norm", 0.0) if r_det["status"] != "NO GRAD" else 0.0
    # The ablation only means anything if the ATTACHED run carried gradient in the first
    # place -- otherwise 0 vs 0 reads as a collapse and silently certifies a broken graph.
    collapsed = bool(v_mid_norm > 0 and det_norm < 1e-3 * v_mid_norm)
    print(f"\n  attached |dL/dV_mid| norm : {v_mid_norm:.6e}")
    print(f"  detached |dL/dV_mid| norm : {det_norm:.6e}")
    print(f"  gradient collapses when the anchor is cut : {collapsed}"
          f"   <- proves the geometry path, not a shortcut")

    ok = bool(v_mid_ok and lora_ok and collapsed and geometry_mediated
              and coverage >= args.min_coverage)

    report = {
        "graph": "L_final -> Wan(completion) -> A -> warp -> VGGT -> V_mid -> Wan(gen) -> LoRA",
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "window": {k: win[k] for k in ("clip_id", "start", "motion_score", "d_rot_deg",
                                       "d_trans_norm", "caption")},
        "loss_final": loss.item(),
        "anchor_coverage": coverage,
        "retarget_frame0_identity": {"dR": d0_R, "dt": d0_t},
        "gradients": recs,
        "ablation_detached_anchor": {"record": r_det, "attached_norm": v_mid_norm,
                                     "detached_norm": det_norm, "collapsed": bool(collapsed)},
        "path_attribution": {"geometry_only": r_geom, "colour_only": r_col,
                             "geometry_only_norm": geom_norm, "colour_only_norm": col_norm,
                             "geometry_mediated": geometry_mediated},
        "peak_gpu_gb": peak,
        "success_dL_dVmid_nonzero": bool(v_mid_ok),
        "success_lora_grad_nonzero": bool(lora_ok),
        "success_geometry_mediated": bool(geometry_mediated),
        "passed": ok,
    }
    (out / "gradient_verification.json").write_text(json.dumps(report, indent=2))

    print(f"\npeak GPU memory: {peak:.1f} GB")
    print("\n=== STAGE D/E PATHS ===")
    for f in ("gt.mp4", "mid.mp4", "anchor.mp4", "anchor_alpha.mp4", "comparison.mp4",
              "gradient_verification.json"):
        print(out / f)
    print("=======================")
    print(f"\nSTAGE D/E {'PASSED' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

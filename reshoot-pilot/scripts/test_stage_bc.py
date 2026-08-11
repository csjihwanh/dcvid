"""Stages B and C: backbone loads, VAE passes gradient, the mid-sampler reaches the LoRA.

    CUDA_VISIBLE_DEVICES=0 python scripts/test_stage_bc.py

The decisive checks are the last two: gradient must reach the LoRA both through the
differentiable sampler (Role A) and through a VAE-encoded input (which is how the
anchor path will later carry the final loss back).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rsp.pipeline import ReshootPipeline  # noqa: E402
from rsp.wan_backbone import lora_parameters  # noqa: E402


def gstat(name, t, grad=None):
    g = grad if grad is not None else getattr(t, "grad", None)
    if g is None:
        return {"name": name, "status": "NO GRAD"}
    g = g.float()
    return {"name": name, "status": "ok" if torch.isfinite(g).all() and (g != 0).any()
            else ("NON-FINITE" if not torch.isfinite(g).all() else "ALL ZERO"),
            "absmean": g.abs().mean().item(), "absmax": g.abs().max().item(),
            "norm": g.norm().item(),
            "nonzero_pct": float((g != 0).float().mean()) * 100,
            "finite_pct": float(torch.isfinite(g).float().mean()) * 100}


def show(r):
    if r["status"] == "NO GRAD":
        print(f"  {r['name']:<34} NO GRAD")
    else:
        print(f"  {r['name']:<34} |mean| {r['absmean']:.3e}  |max| {r['absmax']:.3e}  "
              f"norm {r['norm']:.3e}  nz {r['nonzero_pct']:6.2f}%  finite {r['finite_pct']:.0f}%"
              f"  [{r['status']}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=17)
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--out", type=Path,
                    default=Path("/home/jovyan/data-1/csjihwanh/reshoot-pilot/outputs/stage_bc.json"))
    args = ap.parse_args()

    torch.manual_seed(0)
    print("=" * 100)
    print("Stage B/C -- shared backbone, LoRA, VAE gradient transparency, differentiable sampler")
    print("=" * 100)

    print("\nloading Wan2.2-TI2V-5B (one instance) ...")
    pipe = ReshootPipeline(lora_rank=args.lora_rank)
    rep = pipe.parameter_report()
    print("\nparameter report:")
    for k, v in rep.items():
        print(f"  {k:<32} {v:,.0f}" if isinstance(v, (int,)) else f"  {k:<32} {v:,.4f}")

    lat_shape = pipe.latent_shape(args.frames, args.height, args.width)
    print(f"\nlatent shape for {args.frames}x{args.height}x{args.width}: {lat_shape}  "
          f"seq_len {pipe.seq_len(lat_shape)}")

    ctx = pipe.encode_text(["a person walks past a shop window"])

    # ---- VAE gradient transparency (section 3) --------------------------------------
    print("\n[1] VAE encode/decode must pass gradient to their INPUT while params stay frozen")
    vid = torch.rand(args.frames, 3, args.height, args.width, device=pipe.device)
    vid.requires_grad_(True)
    z = pipe.encode_video(vid)
    loss_enc = z.float().pow(2).mean()
    loss_enc.backward()
    r_enc = gstat("d(enc)/d(video)", vid)
    show(r_enc)

    zin = torch.randn(*lat_shape, device=pipe.device, requires_grad=True)
    dec = pipe.decode_latent(zin)
    dec.float().pow(2).mean().backward()
    r_dec = gstat("d(dec)/d(latent)", zin)
    show(r_dec)

    n_vae_train = sum(int(p.requires_grad) for p in pipe.vae.model.parameters())
    print(f"  VAE trainable params: {n_vae_train}  (must be 0)")

    # ---- differentiable sampler -> LoRA ---------------------------------------------
    print(f"\n[2] differentiable mid-sampler ({args.steps} Euler steps) must reach the LoRA")
    torch.cuda.reset_peak_memory_stats()
    img_lat = pipe.encode_video(vid.detach()[:1].repeat(args.frames, 1, 1, 1)).detach()

    for p in pipe.trainable_parameters():
        p.grad = None
    mid_lat = pipe.differentiable_sample(img_lat, ctx, lat_shape, steps=args.steps)
    mid_lat.retain_grad()
    print(f"  V_mid latent {tuple(mid_lat.shape)}  requires_grad={mid_lat.requires_grad}  "
          f"grad_fn={type(mid_lat.grad_fn).__name__}")

    v_mid = pipe.decode_latent(mid_lat)
    v_mid.retain_grad()
    print(f"  V_mid pixels {tuple(v_mid.shape)}  requires_grad={v_mid.requires_grad}")

    probe = torch.randn(v_mid.shape, device=pipe.device,
                        generator=torch.Generator(pipe.device).manual_seed(1))
    loss = (v_mid.float() * probe).sum() / v_mid.numel()
    loss.backward()
    peak = torch.cuda.max_memory_allocated() / 1e9

    lp = lora_parameters(pipe.model)
    lg = torch.cat([p.grad.flatten() for p in lp if p.grad is not None]) if lp else None
    recs = [gstat("d L / d V_mid (pixels)", v_mid),
            gstat("d L / d V_mid (latent)", mid_lat),
            gstat("d L / d LoRA (shared)", lp[0] if lp else None, lg)]
    for r in recs:
        show(r)
    n_with_grad = sum(1 for p in lp if p.grad is not None and p.grad.abs().sum() > 0)
    print(f"  LoRA tensors receiving nonzero grad: {n_with_grad} / {len(lp)}")
    print(f"  peak GPU memory: {peak:.1f} GB")

    ok = (r_enc["status"] == "ok" and r_dec["status"] == "ok"
          and recs[-1]["status"] == "ok" and n_vae_train == 0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"config": vars(args) | {"out": str(args.out)},
                                    "parameter_report": rep,
                                    "latent_shape": list(lat_shape),
                                    "vae_encode_grad": r_enc, "vae_decode_grad": r_dec,
                                    "sampler_grads": recs,
                                    "lora_tensors_with_grad": n_with_grad,
                                    "peak_gpu_gb": peak, "passed": bool(ok)}, indent=2))
    print(f"\nreport: {args.out.resolve()}")
    print(f"\nSTAGE B/C {'PASSED' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

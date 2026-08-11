"""Pilot training: setting1_final_only and setting2_mixed_mid_final (sections 15-20).

    CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29521 \
        scripts/train.py --setting 1
    CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc_per_node=2 --master_port=29522 \
        scripts/train.py --setting 2

(Plain `python` would start a single process and leave the second GPU idle.)

Setting 1 runs only HIGH steps. Setting 2 runs the SAME HIGH sequence, byte for byte,
with LOW steps interleaved -- so the intervention is purely the added intermediate
supervision and not a different final-loss budget (section 17).

A HIGH step keeps one autograd graph from L_final all the way back to the shared LoRA
through the anchor, the renderer and frozen VGGT. Nothing on that path is detached, and
no component of it runs under no_grad. If memory forces a reduction, reduce in the
section-26 order: batch, then clip length, then resolution, then mid-sampler steps.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rsp.dynamicverse import load_cameras, load_depth, load_rgb  # noqa: E402
from rsp.geometry import FrozenVGGT, metric_to_vggt_scale, target_trajectory  # noqa: E402
from rsp.pipeline import ReshootPipeline  # noqa: E402
from rsp.warp import render_anchor, unproject_to_world  # noqa: E402
from rsp.wan_backbone import lora_parameters  # noqa: E402

ROOT = Path("/home/jovyan/data-1/csjihwanh/reshoot-pilot")
IDX = ROOT / "data_index"
CFG = ROOT / "configs"


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                       text=True).strip()
    except Exception:                                              # noqa: BLE001
        return "uncommitted"


def grad_norm(params) -> float:
    gs = [p.grad.detach().float().norm() ** 2 for p in params if p.grad is not None]
    return float(torch.stack(gs).sum().sqrt()) if gs else 0.0


def dist_init():
    """Two ranks per setting, one GPU each (torchrun --nproc_per_node=2).

    Plain data parallelism with a manual gradient all-reduce rather than DDP: the
    training step is not a single module.forward -- it spans the Wan sampler, frozen
    VGGT, the splatter and a second Wan call -- and wrapping that in DistributedDataParallel
    would mean forcing the whole chain through one nn.Module just to satisfy DDP's
    autograd hooks. Averaging .grad after backward is equivalent here and leaves the
    graph untouched, which is the thing this experiment cannot afford to risk.

    Model-sharding (FSDP) is deliberately not used: peak is 87 GB against 183 GB per
    B200, so there is no memory pressure to relieve, and sharding would add
    resharding hooks along the very path section 26 forbids weakening.
    """
    import torch.distributed as dist
    if "RANK" not in os.environ:
        return 0, 1, 0
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    return dist.get_rank(), dist.get_world_size(), local_rank


def allreduce_grads(params, world_size):
    """Average gradients across ranks so every rank applies the same update."""
    if world_size == 1:
        return
    import torch.distributed as dist
    for p in params:
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad /= world_size


def broadcast_params(params, world_size):
    """Rank 0's initialisation wins, so the replicas start bit-identical."""
    if world_size == 1:
        return
    import torch.distributed as dist
    for p in params:
        dist.broadcast(p.data, src=0)


class Trainer:
    def __init__(self, args):
        self.args = args
        self.rank, self.world_size, self.local_rank = dist_init()
        self.is_main = self.rank == 0
        # Must be the *indexed* device. WanTI2V takes device_id=device.index, and a bare
        # "cuda" has index None -> both ranks would land on GPU 0.
        self.dev = torch.device(f"cuda:{self.local_rank}")
        self.pipe = ReshootPipeline(device=str(self.dev), lora_rank=args.lora_rank,
                                    adapter_depth=args.adapter_depth)
        self.vggt = FrozenVGGT(device=str(self.dev)) if args.setting in (1, 2) else None
        self.params = self.pipe.trainable_parameters()
        broadcast_params(self.params, self.world_size)
        self.opt = torch.optim.AdamW(self.params, lr=args.lr, weight_decay=args.weight_decay,
                                     betas=(0.9, 0.95))
        self.high = json.loads((IDX / "high_camera_train.json").read_text())
        self.low = json.loads((IDX / "low_camera_train.json").read_text())
        self.order = json.loads((CFG / "shared_batch_order.json").read_text())
        self.out = (ROOT / "outputs" / args.name).resolve()
        (self.out / "ckpt").mkdir(parents=True, exist_ok=True)
        self.step = 0
        self.wandb = None

    # ------------------------------------------------------------------ data

    def batch(self, win):
        idx = win["frames"][: self.args.frames]
        gt = load_rgb(win["path"], idx, size=(self.args.width, self.args.height)).to(self.dev)
        E_gt, _ = load_cameras(win["path"])
        return gt, E_gt[idx].to(self.dev)

    # ------------------------------------------------------------------ steps

    def low_step(self, win):
        """(I_0,c) -> Wan -> L_mid on a LOW-camera clip. No VGGT, no completion."""
        gt, _ = self.batch(win)
        ctx = self.pipe.encode_text([win["caption"]])
        clean = self.pipe.encode_video(gt).detach()
        loss, meta = self.pipe.flow_loss(clean, ctx, seed=self.step)
        return loss, {"loss_mid": float(loss), "sigma": meta["sigma"]}

    def high_step(self, win, high_idx: int):
        """Full chain; L_final only. Section 8-13.

        `high_idx` (not self.step) seeds the sampler and the flow loss. self.step
        counts LOW steps too, so seeding from it would give Setting 1 seeds 1,2,3...
        and Setting 2 seeds 2,4,6... -- different noise and sigma on the very steps
        section 17 requires to be identical across the two runs.
        """
        a = self.args
        seed = a.seed + high_idx
        gt, E_gt = self.batch(win)
        ctx = self.pipe.encode_text([win["caption"]])
        lat_shape = self.pipe.latent_shape(a.frames, a.height, a.width)

        img_lat = self.pipe.encode_video(gt[:1].repeat(a.frames, 1, 1, 1)).detach()
        mid_lat = self.pipe.differentiable_sample(img_lat, ctx, lat_shape, steps=a.mid_steps,
                                                  seed=seed)
        v_mid = self.pipe.decode_latent(mid_lat)
        v_mid.retain_grad()

        pred = self.vggt(v_mid)
        depth, extr, intr = pred["depth"], pred["extrinsics"], pred["intrinsics"]
        depth.retain_grad()
        world = unproject_to_world(depth, extr, intr)

        # metres -> VGGT units, and no detach on E_0^VGGT (see rsp.geometry)
        depth_dv = load_depth(win["path"], win["frames"][: a.frames]).to(self.dev)
        s_scale = metric_to_vggt_scale(depth, depth_dv)
        R_new, t_new = target_trajectory(E_gt.to(world.dtype), extr.to(world.dtype),
                                         trans_scale=s_scale.to(world.dtype))
        A, alpha, _ = render_anchor(v_mid, world, R_new.to(world.dtype), t_new.to(world.dtype),
                                    intr, sigma=a.sigma, radius=a.splat_radius)
        coverage = alpha.mean()

        z_a = self.pipe.encode_video(A.clamp(0, 1))
        a_lat = F.interpolate(alpha[None, None].float(), size=tuple(z_a.shape[-3:]),
                              mode="trilinear", align_corners=False)[0]
        gt_lat = self.pipe.encode_video(gt).detach()
        loss, meta = self.pipe.flow_loss(gt_lat, ctx, seed=seed,
                                         anchor=z_a[None], anchor_alpha=a_lat[None])
        self._last = {"v_mid": v_mid, "depth": depth}
        cov = float(coverage)
        # Section 12 wants collapsed-coverage windows rejected or flagged. We FLAG rather
        # than skip: skipping would drop a step from the shared HIGH sequence, and the two
        # settings would diverge on which ones they dropped (their V_mid differs), breaking
        # the section-17 control that both see identical final supervision.
        return loss, {"loss_final": float(loss), "sigma": meta["sigma"],
                      "anchor_coverage": cov,
                      "low_coverage": int(cov < self.args.min_coverage),
                      "camera_motion_score": win["motion_score"],
                      "vggt_metric_scale": float(s_scale)}

    # ------------------------------------------------------------------ loop

    def run(self):
        a = self.args
        import wandb
        # No API key on this box. Offline keeps the run from blocking on a login prompt;
        # `wandb sync <dir>` uploads it later without changing anything recorded here.
        if not (os.environ.get("WANDB_API_KEY") or Path("~/.netrc").expanduser().is_file()):
            os.environ.setdefault("WANDB_MODE", "offline")
        if self.is_main:
            self.wandb = wandb.init(project=a.wandb_project, group=a.wandb_group,
                                    name=a.name, dir=str(self.out), config=self.manifest())
        torch.cuda.reset_peak_memory_stats()
        peak = {"low": 0.0, "high": 0.0}

        # each optimizer step consumes world_size windows from the shared order
        n_high = min(a.max_high_steps,
                     len(self.order["high_index_order"]) // self.world_size)
        for h in range(n_high):
            if a.setting == 2:                       # LOW first, then the shared HIGH
                self.step += 1
                lo = self.order["low_index_order"]
                win = self.low[lo[(h * self.world_size + self.rank) % len(lo)]]
                torch.cuda.reset_peak_memory_stats()
                loss, log = self.low_step(win)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                allreduce_grads(self.params, self.world_size)
                log["grad_norm_lora"] = grad_norm(lora_parameters(self.pipe.model))
                torch.nn.utils.clip_grad_norm_(self.params, a.clip_grad)
                self.opt.step()
                peak["low"] = max(peak["low"], torch.cuda.max_memory_allocated() / 1e9)
                self.log({"step_type": 0, **log, "peak_gb": peak["low"]})

            self.step += 1
            ho = self.order["high_index_order"]
            win = self.high[ho[(h * self.world_size + self.rank) % len(ho)]]
            torch.cuda.reset_peak_memory_stats()
            loss, log = self.high_step(win, h)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            allreduce_grads(self.params, self.world_size)
            log["grad_norm_lora"] = grad_norm(lora_parameters(self.pipe.model))
            log["grad_norm_adapter"] = grad_norm(list(self.pipe.adapter.parameters()))
            vm = self._last["v_mid"]
            log["grad_norm_v_mid"] = float(vm.grad.norm()) if vm.grad is not None else 0.0
            dp = self._last["depth"]
            log["grad_norm_vggt_depth"] = float(dp.grad.norm()) if dp.grad is not None else 0.0
            torch.nn.utils.clip_grad_norm_(self.params, a.clip_grad)
            self.opt.step()
            peak["high"] = max(peak["high"], torch.cuda.max_memory_allocated() / 1e9)
            self.log({"step_type": 1, **log, "peak_gb": peak["high"]})

            if a.val_every and (h + 1) % a.val_every == 0:
                self.validate(h + 1)
            if (h + 1) % a.ckpt_every == 0:
                self.save(h + 1)
        self.save(n_high)
        print(json.dumps({"rank": self.rank, "peak_gb_low": peak["low"],
                          "peak_gb_high": peak["high"]}, indent=1))
        if self.wandb:
            self.wandb.finish()

    def validate(self, tag):
        """Fixed-sample qualitative videos + camera diagnostics (sections 20-22).

        Rank 0 only: every rank holds identical parameters after the all-reduce, so
        replicating this on both would just duplicate the videos and the W&B payload.
        """
        if not self.is_main:
            return
        from rsp.validation import run_validation
        fixed = json.loads((CFG / "fixed_validation_samples.json").read_text())
        metrics, out = run_validation(self.pipe, self.vggt, fixed, self.args,
                                      self.step, self.out / "validation", self.wandb)
        print(f"  [val step {self.step}] " +
              "  ".join(f"{k}={v:.4g}" for k, v in metrics.items()))
        print(f"  videos -> {out}")

    def log(self, d):
        if not self.is_main:
            return
        d = {**d, "lr": self.opt.param_groups[0]["lr"], "step": self.step}
        if self.wandb:
            self.wandb.log(d, step=self.step)
        keys = ("loss_mid", "loss_final", "grad_norm_lora", "grad_norm_v_mid",
                "anchor_coverage", "peak_gb")
        print(f"[{self.args.name} step {self.step:5d}] " +
              "  ".join(f"{k}={d[k]:.4g}" for k in keys if k in d), flush=True)

    def save(self, tag):
        if not self.is_main:
            return
        p = self.out / "ckpt" / f"step_{tag:06d}.pt"
        torch.save({"step": self.step,
                    "lora": {n: q.detach().cpu() for n, q in self.pipe.model.named_parameters()
                             if "lora_" in n},
                    "adapter": self.pipe.adapter.state_dict(),
                    "optimizer": self.opt.state_dict(),
                    "manifest": self.manifest()}, p)
        print(f"  checkpoint -> {p}")

    def manifest(self):
        a = self.args
        return {"git_commit": git_commit(),
                "wan_ckpt": "/home/jovyan/data-1/csjihwanh/scam/Wan2.2/weights/Wan2.2-TI2V-5B",
                "vggt_ckpt": "/home/jovyan/data-1/csjihwanh/vggt-omega/checkpoints/vggt_omega_1b_512.pt",
                "dataset_index": str(IDX), "shared_order": str(CFG / "shared_batch_order.json"),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", type=int, choices=[1, 2], required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--frames", type=int, default=17)
    ap.add_argument("--height", type=int, default=224)
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--mid-steps", type=int, default=2)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--adapter-depth", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip-grad", type=float, default=1.0)
    ap.add_argument("--sigma", type=float, default=1.1)
    ap.add_argument("--splat-radius", type=int, default=2)
    ap.add_argument("--min-coverage", type=float, default=0.25,
                    help="anchor coverage below this is flagged in the logs (section 12)")
    ap.add_argument("--max-high-steps", type=int, default=400)
    ap.add_argument("--ckpt-every", type=int, default=50)
    ap.add_argument("--val-every", type=int, default=100,
                    help="run fixed-sample video logging + camera diagnostics every N HIGH steps (0 disables)")
    ap.add_argument("--val-steps", type=int, default=8)
    ap.add_argument("--val-high", type=int, default=4)
    ap.add_argument("--val-low", type=int, default=4)
    ap.add_argument("--wandb-project", default="wan_vggt_dynamicverse_reshoot")
    ap.add_argument("--wandb-group", default="mid_supervision_ablation_v1")
    ap.add_argument("--world-note", default="2 GPUs per setting via torchrun --nproc_per_node=2")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.name is None:
        args.name = ("setting1_final_only_gpu01" if args.setting == 1
                     else "setting2_mixed_gpu23")
    torch.manual_seed(args.seed)

    t = Trainer(args)
    if t.is_main:
        print("=== EXPERIMENT PATHS ===")
    print(f"Project root:\n{ROOT}\n")
    print(f"Dataset indices:\n{IDX}\n")
    print(f"Shared HIGH batch order:\n{CFG / 'shared_batch_order.json'}\n")
    print(f"Fixed validation set:\n{CFG / 'fixed_validation_samples.json'}\n")
    print(f"Run output:\n{t.out}\n")
    print(f"Checkpoints:\n{t.out / 'ckpt'}\n")
    print(f"Gradient verification report:\n{ROOT / 'outputs/stage_de/gradient_verification.json'}\n")
    print(f"W&B directory:\n{t.out}\n")
    print("========================")
    t.run()


if __name__ == "__main__":
    main()

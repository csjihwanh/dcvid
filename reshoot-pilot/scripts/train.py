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
import math
import os
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rsp.conventions import apply_pose_scale  # noqa: E402
from rsp.datasource import load_cameras, load_depth, load_rgb  # noqa: E402
from rsp.geometry import FrozenVGGT, metric_to_vggt_scale, target_trajectory  # noqa: E402
from rsp.pipeline import ReshootPipeline  # noqa: E402
from rsp.warp import render_anchor, unproject_to_world  # noqa: E402
from rsp.wan_backbone import is_lora_param, lora_parameters  # noqa: E402

ROOT = Path("/home/jovyan/data-1/csjihwanh/reshoot-pilot")
# Corpus selection lives here rather than in the Trainer because the index and the
# fixed-validation/shared-order configs must agree: a SpatialVID run indexes different
# clips AND replays a different HIGH order, so pointing at one without the other would
# silently validate on windows the run never trains over.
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


def mean_logs(logs: list[dict]) -> dict:
    """Collapse per-micro-batch logs into one row.

    With --accum > 1 a single optimizer step spans several windows; logging only the last
    would misreport losses and coverage as if the batch were still one window.
    """
    if not logs:
        return {}
    out = {}
    for k in logs[0]:
        vals = [d[k] for d in logs if isinstance(d.get(k), (int, float))]
        out[k] = sum(vals) / len(vals) if vals else logs[-1][k]
    return out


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
    # validate() runs on rank 0 only, so ranks 1..n-1 sit in the next all-reduce for the
    # whole validation pass. NCCL's default watchdog is 10 minutes; a validation over
    # --val-high 32 clips at --val-steps 8 exceeds that and would abort the job. The
    # collectives themselves are milliseconds, so a long timeout costs nothing and only
    # removes a failure mode that scales with the validation set.
    dist.init_process_group(backend="nccl", timeout=timedelta(hours=2))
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
        variants, role_mid, role_final = {
            "shared":       (("shared",),            "shared", "shared"),
            "separate":     (("mid", "reshoot"),     "mid",    "reshoot"),
            "reshoot_only": (("reshoot",),            None,    "reshoot"),
        }[args.lora_mode]
        self.pipe = ReshootPipeline(device=str(self.dev), lora_rank=args.lora_rank,
                                    adapter_depth=args.adapter_depth,
                                    lora_variants=variants, role_mid=role_mid,
                                    role_final=role_final)
        if args.lora_mode == "reshoot_only" and args.setting == 2:
            # low_step trains the V_mid generator, and in this mode there is nothing
            # there to train -- every LOW gradient would be exactly zero.
            raise SystemExit("--lora-mode reshoot_only requires --setting 1 "
                             "(no LOW steps: V_mid is frozen)")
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
        self.start_high = 0
        self._high_idx = 0
        self.best_metric = None
        self.wandb = None
        self.opt_steps = 0            # optimizer steps taken, drives the LR schedule
        self.total_opt_steps = 1      # set in run() once n_high is known
        if args.resume:
            self.load(Path(args.resume))

    def _apply_lr(self):
        """Linear warmup then cosine decay, applied per optimizer step.

        The first SpatialVID run held lr=1e-4 flat for 37k updates on an effective batch
        of 4. The LoRA moved 45.8% in relative norm between steps 30k and 37k -- still
        travelling fast that late -- while both losses stayed flat, which is a random
        walk rather than convergence. A decay gives the walk somewhere to settle.
        """
        a = self.args
        if a.warmup_steps and self.opt_steps < a.warmup_steps:
            scale = (self.opt_steps + 1) / a.warmup_steps
        elif a.lr_final_frac >= 1.0:
            scale = 1.0
        else:
            done = max(0, self.opt_steps - a.warmup_steps)
            total = max(1, self.total_opt_steps - a.warmup_steps)
            cos = 0.5 * (1.0 + math.cos(math.pi * min(1.0, done / total)))
            scale = a.lr_final_frac + (1.0 - a.lr_final_frac) * cos
        for g in self.opt.param_groups:
            g["lr"] = a.lr * scale

    def _update(self, log: dict):
        """All-reduce the accumulated gradient, clip, set the LR, and step.

        Gradient norms are read after the all-reduce and before clipping, matching what
        the earlier runs logged so the two are comparable.
        """
        allreduce_grads(self.params, self.world_size)
        log["grad_norm_lora"] = grad_norm(lora_parameters(self.pipe.model))
        for v in self.pipe.lora_variants:
            log[f"grad_norm_lora_{v}"] = grad_norm(lora_parameters(self.pipe.model, v))
        log["grad_norm_adapter"] = grad_norm(list(self.pipe.adapter.parameters()))
        torch.nn.utils.clip_grad_norm_(self.params, self.args.clip_grad)
        self._apply_lr()
        self.opt.step()
        self.opt_steps += 1
        self.log(log)

    def load(self, path: Path):
        """Restore LoRA, adapter, optimizer and position in the shared HIGH sequence.

        Resuming must re-enter the *same* HIGH index, not just the same step count:
        the seed is base_seed + high_idx, so restarting at the wrong index would give
        this run different noise from its counterpart and break the section-17 control.
        """
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.pipe.model.load_state_dict(ck["lora"], strict=False)
        self.pipe.adapter.load_state_dict(ck["adapter"])
        self.opt.load_state_dict(ck["optimizer"])
        self.step = int(ck.get("step", 0))
        self.start_high = int(ck.get("high_idx", 0))
        # Without this the LR schedule restarts from warmup on every resume, which would
        # re-raise the learning rate late in training every time the job is restarted.
        self.opt_steps = int(ck.get("opt_steps", 0))
        self.best_metric = ck.get("best_metric")
        if self.is_main:
            print(f"  resumed from {path} at step {self.step}, HIGH index {self.start_high}")

    # ------------------------------------------------------------------ data

    def batch(self, win):
        idx = win["frames"][: self.args.frames]
        gt = load_rgb(win["path"], idx, size=(self.args.width, self.args.height)).to(self.dev)
        E_gt, _ = load_cameras(win["path"])
        # dynpose-100k poses live in an arbitrary COLMAP gauge; the per-clip scalar that
        # puts them back into the clip's metric depth scale is solved during QC and
        # carried in the index. Metric subsets store 1.0 and are unaffected.
        E_gt = apply_pose_scale(E_gt, float(win.get("pose_scale", 1.0)))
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
        # Under --lora-mode reshoot_only nothing upstream of VGGT is trainable, so v_mid
        # and depth arrive with requires_grad=False and retain_grad() is an error rather
        # than a no-op. The anchor is then a fixed conditioning signal, which is exactly
        # what that arm is testing; grad_norm_v_mid simply logs 0.
        if v_mid.requires_grad:
            v_mid.retain_grad()

        pred = self.vggt(v_mid)
        depth, extr, intr = pred["depth"], pred["extrinsics"], pred["intrinsics"]
        if depth.requires_grad:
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

        # one optimizer step consumes world_size * accum windows
        group = self.world_size * a.accum
        n_high = min(a.max_high_steps, len(self.order["high_index_order"]) // group)
        # LOW and HIGH share an update when fused, so the schedule spans n_high steps;
        # unfused they alternate and there are two updates per iteration.
        per_iter = 1 if (a.fuse_objectives or a.setting != 2) else 2
        self.total_opt_steps = max(1, n_high * per_iter)

        # Step 0 is the untrained baseline. The first SpatialVID run had no such point --
        # its earliest validation was already 1000 HIGH steps in -- which left every later
        # number uninterpretable: nobody could say whether 5.8 deg was better or worse
        # than doing nothing at all.
        if a.val_every and self.start_high == 0:
            self.validate(0)

        for h in range(self.start_high, n_high):
            self.opt.zero_grad(set_to_none=True)
            lo, ho = self.order["low_index_order"], self.order["high_index_order"]
            low_logs, high_logs = [], []

            for m in range(a.accum):
                slot = (h * a.accum + m) * self.world_size + self.rank
                if a.setting == 2:
                    self.step += 1
                    win = self.low[lo[slot % len(lo)]]
                    torch.cuda.reset_peak_memory_stats()
                    loss, log = self.low_step(win)
                    (loss / a.accum).backward()
                    low_logs.append(log)
                    peak["low"] = max(peak["low"], torch.cuda.max_memory_allocated() / 1e9)
                    if not a.fuse_objectives:
                        continue
                self.step += 1
                win = self.high[ho[slot % len(ho)]]
                torch.cuda.reset_peak_memory_stats()
                loss, log = self.high_step(win, h * a.accum + m)
                (loss / a.accum).backward()
                vm, dp = self._last["v_mid"], self._last["depth"]
                log["grad_norm_v_mid"] = float(vm.grad.norm()) if vm.grad is not None else 0.0
                log["grad_norm_vggt_depth"] = float(dp.grad.norm()) if dp.grad is not None else 0.0
                high_logs.append(log)
                peak["high"] = max(peak["high"], torch.cuda.max_memory_allocated() / 1e9)

            if a.fuse_objectives or a.setting != 2:
                self._update({**mean_logs(low_logs), **mean_logs(high_logs),
                              "step_type": 1, "peak_gb": peak["high"]})
            else:
                # unfused: LOW gradients are already accumulated, so land that update
                # first, then re-accumulate the HIGH pass on a cleared grad buffer.
                self._update({**mean_logs(low_logs), "step_type": 0, "peak_gb": peak["low"]})
                self.opt.zero_grad(set_to_none=True)
                for m in range(a.accum):
                    slot = (h * a.accum + m) * self.world_size + self.rank
                    self.step += 1
                    win = self.high[ho[slot % len(ho)]]
                    torch.cuda.reset_peak_memory_stats()
                    loss, log = self.high_step(win, h * a.accum + m)
                    (loss / a.accum).backward()
                    vm, dp = self._last["v_mid"], self._last["depth"]
                    log["grad_norm_v_mid"] = float(vm.grad.norm()) if vm.grad is not None else 0.0
                    log["grad_norm_vggt_depth"] = float(dp.grad.norm()) if dp.grad is not None else 0.0
                    high_logs.append(log)
                    peak["high"] = max(peak["high"], torch.cuda.max_memory_allocated() / 1e9)
                self._update({**mean_logs(high_logs), "step_type": 1, "peak_gb": peak["high"]})

            self._high_idx = h + 1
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
        self.maybe_save_best(metrics)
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

    def _write_ckpt(self, path: Path):
        tmp = path.with_suffix(".tmp")
        torch.save({"step": self.step, "high_idx": self._high_idx,
                    "opt_steps": self.opt_steps,
                    "best_metric": self.best_metric,
                    "lora_mode": self.args.lora_mode,
                    "lora": {n: q.detach().cpu() for n, q in self.pipe.model.named_parameters()
                             if is_lora_param(n)},
                    "adapter": self.pipe.adapter.state_dict(),
                    "optimizer": self.opt.state_dict(),
                    "manifest": self.manifest()}, tmp)
        tmp.replace(path)                      # rename is atomic: never a torn last.pt

    def save(self, tag=None):
        """Only two checkpoints are kept: the newest, and the best seen so far.

        An open-ended run would otherwise accumulate ~290 MB per save indefinitely
        (LoRA + adapter + two AdamW moments) on a volume already at 99%.
        """
        if not self.is_main:
            return
        self._write_ckpt(self.out / "ckpt" / "last.pt")

    def maybe_save_best(self, metrics: dict):
        """Promote to best.pt on improvement in the selection metric.

        Selection is on validation trajectory-rotation error -- the downstream quality
        the experiment is about -- not on the training loss, which plateaus early and
        would pick an essentially arbitrary step.
        """
        if not self.is_main:
            return
        value = metrics.get(self.args.best_metric)
        if value is None:
            return
        if self.best_metric is None or value < self.best_metric:
            prev = self.best_metric
            self.best_metric = float(value)
            self._write_ckpt(self.out / "ckpt" / "best.pt")
            print(f"  new best {self.args.best_metric}={value:.4f} "
                  f"(was {prev if prev is None else round(prev, 4)}) -> ckpt/best.pt")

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
    ap.add_argument("--lora-mode", default="shared",
                    choices=("shared", "separate", "reshoot_only"),
                    help="shared: one LoRA for both roles (the original design). "
                         "separate: LoRA_mid for V_mid generation, LoRA_reshoot for the "
                         "anchor-conditioned final -- separate parameters AND separate "
                         "AdamW moments. reshoot_only: no LoRA on V_mid at all, so the "
                         "intermediate video comes from stock frozen Wan.")
    ap.add_argument("--adapter-depth", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip-grad", type=float, default=1.0)
    ap.add_argument("--accum", type=int, default=1,
                    help="micro-batches per optimizer step. Effective batch is "
                         "world_size * accum; at accum=1 the gradient is 4 windows and "
                         "is dominated by the per-step sigma draw (section 'noise').")
    ap.add_argument("--warmup-steps", type=int, default=0,
                    help="linear LR warmup over this many optimizer steps")
    ap.add_argument("--fuse-objectives", action="store_true",
                    help="setting 2 only: accumulate the LOW and HIGH gradients into ONE "
                         "update on grad(L_mid + L_final) instead of two alternating "
                         "updates. Alternating feeds two different objectives into a "
                         "single AdamW momentum buffer (beta1=0.9, ~10-step memory), so "
                         "every update is contaminated by the other objective. Default "
                         "off preserves the original alternating behaviour.")
    ap.add_argument("--lr-final-frac", type=float, default=1.0,
                    help="cosine-decay the LR to this fraction of --lr by the end of "
                         "training. 1.0 keeps the constant-LR behaviour.")
    ap.add_argument("--sigma", type=float, default=1.1)
    ap.add_argument("--splat-radius", type=int, default=2)
    ap.add_argument("--min-coverage", type=float, default=0.25,
                    help="anchor coverage below this is flagged in the logs (section 12)")
    ap.add_argument("--max-high-steps", type=int, default=400)
    ap.add_argument("--ckpt-every", type=int, default=50)
    ap.add_argument("--best-metric", default="val_final_traj_rot_err_deg",
                    help="validation key selecting best.pt (lower is better)")
    ap.add_argument("--val-every", type=int, default=100,
                    help="run fixed-sample video logging + camera diagnostics every N HIGH steps (0 disables)")
    ap.add_argument("--val-steps", type=int, default=8)
    ap.add_argument("--val-high", type=int, default=4,
                    help="clips averaged into val_final_traj_rot_err_deg. At 4 the "
                         "standard error is ~1.2 deg, which is larger than any effect "
                         "the run is trying to detect.")
    ap.add_argument("--val-low", type=int, default=4)
    ap.add_argument("--val-videos", type=int, default=4,
                    help="write qualitative videos for the first N validation clips; "
                         "metrics still use all of --val-high / --val-low")
    ap.add_argument("--wandb-project", default="wan_vggt_dynamicverse_reshoot")
    ap.add_argument("--wandb-group", default="mid_supervision_ablation_v1")
    ap.add_argument("--world-note", default="2 GPUs per setting via torchrun --nproc_per_node=2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None, help="checkpoint .pt to resume from")
    ap.add_argument("--index-dir", type=Path, default=None,
                    help="dataset index directory (default: <root>/data_index)")
    ap.add_argument("--config-dir", type=Path, default=None,
                    help="fixed-validation + shared-order directory (default: <root>/configs)")
    args = ap.parse_args()

    global IDX, CFG
    if args.index_dir is not None:
        IDX = args.index_dir.resolve()
    if args.config_dir is not None:
        CFG = args.config_dir.resolve()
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

"""Section 22 diagnostics + section 20 videos, run post-hoc on a saved checkpoint.

    CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py \
        --ckpt outputs/setting1_final_only_gpu01/ckpt/step_000400.pt

Evaluating from checkpoints rather than inside the training loop keeps the two pilot
runs exactly as launched (same shared HIGH sequence, same step count) while still
answering the two questions the experiment is for:

  1. is V_mid more camera-stable under intermediate supervision?
  2. does the reshoot follow the target trajectory more closely?

Both settings are evaluated on the SAME fixed validation clips with the SAME seed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rsp.geometry import FrozenVGGT  # noqa: E402
from rsp.pipeline import ReshootPipeline  # noqa: E402
from rsp.validation import run_validation  # noqa: E402

ROOT = Path("/home/jovyan/data-1/csjihwanh/reshoot-pilot")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--frames", type=int, default=17)
    ap.add_argument("--height", type=int, default=224)
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--val-steps", type=int, default=8,
                    help="sampler steps for validation (no gradient, so more is affordable)")
    ap.add_argument("--val-high", type=int, default=6)
    ap.add_argument("--val-low", type=int, default=6)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--adapter-depth", type=int, default=1)
    ap.add_argument("--sigma", type=float, default=1.1)
    ap.add_argument("--splat-radius", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    out_root = args.out or (args.ckpt.parent.parent / "validation")
    out_root = Path(out_root).resolve()

    print("=" * 96)
    print(f"post-hoc validation of {args.ckpt}")
    print(f"  trained step {ckpt.get('step')}")
    print("=" * 96)

    pipe = ReshootPipeline(lora_rank=args.lora_rank, adapter_depth=args.adapter_depth)
    vggt = FrozenVGGT()

    # restore the trained LoRA + adapter into the frozen backbone
    missing = pipe.model.load_state_dict(ckpt["lora"], strict=False)
    pipe.adapter.load_state_dict(ckpt["adapter"])
    n_loaded = len(ckpt["lora"])
    print(f"  restored {n_loaded} LoRA tensors, adapter OK "
          f"(unexpected keys: {len(missing.unexpected_keys)})")

    fixed = json.loads((ROOT / "configs/fixed_validation_samples.json").read_text())
    metrics, out = run_validation(pipe, vggt, fixed, args, int(ckpt.get("step", 0)),
                                  out_root, wandb_run=None)

    print("\n--- section 22 diagnostics ---")
    for k, v in metrics.items():
        print(f"  {k:<36} {v:.6f}")

    report = {"checkpoint": str(args.ckpt.resolve()), "step": ckpt.get("step"),
              "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
              "metrics": metrics, "video_dir": str(out)}
    (out / "diagnostics.json").write_text(json.dumps(report, indent=2))
    print(f"\nvideos + diagnostics: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

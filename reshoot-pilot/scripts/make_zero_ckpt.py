#!/usr/bin/env python
"""Write a checkpoint with the LoRA and adapter zeroed -- the untrained control.

Run v1 has no step-0 validation, so "v1 is flat at 5.83 deg" is unanchored: it is equally
consistent with (A) the LoRA never learned anything and 5.83 is what the untrained model
scores, and (B) the LoRA learned everything within its first 500 optimiser steps, before
the first validation at step 2000, and then plateaued. Those imply very different things
about v2, whose warmup makes it traverse the same transition slowly and in view of the
validation schedule.

Zeroing the LoRA B matrices makes the adapter an identity and the backbone the stock
Wan2.2, so scoring this checkpoint on the same protocol as v1 and v2 supplies the missing
baseline and separates the two readings.

  python scripts/make_zero_ckpt.py --src outputs/setting2_spatialvid_v2/ckpt/last.pt \
      --dst outputs/headtohead/zero.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    a = ap.parse_args()

    ck = torch.load(a.src, map_location="cpu", weights_only=False)
    ck["lora"] = {k: torch.zeros_like(v) for k, v in ck["lora"].items()}
    ck["adapter"] = {k: torch.zeros_like(v) for k, v in ck["adapter"].items()}
    ck.pop("optimizer", None)
    ck["step"] = 0
    a.dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, a.dst)
    print(f"zeroed {len(ck['lora'])} LoRA + {len(ck['adapter'])} adapter tensors -> {a.dst}")


if __name__ == "__main__":
    main()

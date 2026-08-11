"""Video writing for qualitative logging. Deliberately outside every autograd graph."""
from __future__ import annotations

from pathlib import Path

import torch


def save_video(path, frames: torch.Tensor, fps: int = 8, repeat: int = 3) -> Path:
    """frames (S,3,H,W) in [0,1] -> mp4. Encoding is a side effect, never a graph node."""
    import cv2

    path = Path(path)
    a = (frames.detach().float().clamp(0, 1).permute(0, 2, 3, 1) * 255)
    a = a.to(torch.uint8).cpu().numpy()
    S, H, W, _ = a.shape
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError(f"could not open VideoWriter for {path}")
    for i in range(S):
        for _ in range(repeat):
            writer.write(a[i][:, :, ::-1])
    writer.release()
    return path

"""Video writing for qualitative logging. Deliberately outside every autograd graph."""
from __future__ import annotations

from pathlib import Path

import torch


FFMPEG = "/home/jovyan/data-1/csjihwanh/.envs/lift4d/bin/ffmpeg"


def save_video(path, frames: torch.Tensor, fps: int = 8, repeat: int = 3) -> Path:
    """frames (S,3,H,W) in [0,1] -> H.264 mp4. Encoding is a side effect, never a graph node.

    Piped through ffmpeg to libx264 rather than cv2.VideoWriter. OpenCV's default
    'mp4v' fourcc writes MPEG-4 Part 2, which no browser will decode in an HTML5
    <video> element -- W&B accepts the upload and then shows a permanent loading
    spinner. H.264 + yuv420p is the combination that actually plays.

    Odd dimensions are padded to even because yuv420p requires even width/height.
    """
    import subprocess

    path = Path(path)
    a = (frames.detach().float().clamp(0, 1).permute(0, 2, 3, 1) * 255)
    a = a.to(torch.uint8).cpu().numpy()
    S, H, W, _ = a.shape

    cmd = [FFMPEG, "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
           "-i", "pipe:0",
           "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
           "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p",
           "-crf", "20", "-preset", "fast", "-movflags", "+faststart", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for i in range(S):
        for _ in range(repeat):
            proc.stdin.write(a[i].tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode()[:400]
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {path}: {err}")
    return path

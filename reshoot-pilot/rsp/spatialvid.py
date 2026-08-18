"""SpatialVID-HQ clip loading, with the same call signatures as rsp.dynamicverse.

A clip is addressed by its ANNOTATION directory; the depth zip and the mp4 live in
parallel trees under the same group and clip id, so one path identifies all three.

    annotations/group_0001/<cid>/   poses.npy, intrinsics.npy, indexes.txt,
                                   dyn_masks.npz, caption.json, instructions.json
    depths/group_0001/<cid>.zip     15 EXR frames, channel "Z", INVERSE depth
    videos/group_0001/<cid>.mp4     1280x720, 87 frames

Indices passed to these functions are ANNOTATION indices (0..14), matching poses,
intrinsics and depth frames one-for-one. load_rgb maps them through indexes.txt to the
video frames they were annotated from (stride 6), so a window means the same thing here
as it does for DynamicVerse.

Two things differ from what the README promises and are handled rather than trusted:

  inverse depth  Section 6 of the dataset card stores 1/z, so metric depth is the
                 reciprocal. Zero encodes invalid, and stays zero rather than becoming
                 an infinity that would poison the unprojection.
  metric scale   Poses are documented as metres, but the QC sweep finds the depth is
                 only affine-consistent with them -- the consistency-maximising scale is
                 1.25 or 2.0 far more often than 1.0, and varies per clip. The recovered
                 scalar therefore rides in the index as `pose_scale` and is applied by
                 the caller through conventions.apply_pose_scale, exactly as for
                 dynpose-100k.

All camera matrices leave this module as **world-to-camera** (see rsp.conventions).
"""
from __future__ import annotations

import json
import os
import tempfile
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

DEFAULT_ROOT = Path("/home/jovyan/data/csjihwanh/dataset/SpatialVID-HQ")


def paths_for(clip_dir) -> tuple[Path, Path, Path]:
    """(annotation dir, depth zip, mp4) from the annotation dir alone."""
    ann = Path(clip_dir)
    cid, group = ann.name, ann.parent.name
    root = ann.parent.parent.parent
    return ann, root / "depths" / group / f"{cid}.zip", root / "videos" / group / f"{cid}.mp4"


@lru_cache(maxsize=8192)
def _video_frame_indices(ann_str: str) -> tuple[int, ...]:
    """Annotation index -> video frame number, from indexes.txt."""
    nums = [int(v) for v in (Path(ann_str) / "indexes.txt").read_text().split()
            if v.lstrip("-").isdigit()]
    return tuple(nums[1:][1::2])                      # count, then (ann idx, video frame) pairs


def read_caption(clip_dir) -> str:
    """Scene-level caption; SpatialVID splits it into a summary and a longer description."""
    p = Path(clip_dir) / "caption.json"
    if not p.is_file():
        return ""
    try:
        c = json.loads(p.read_text())
    except json.JSONDecodeError:
        return ""
    if isinstance(c, str):
        return c.strip()
    for k in ("SceneSummary", "SceneDescription", "caption"):
        if isinstance(c.get(k), str) and c[k].strip():
            return c[k].strip()
    return ""


def _quat_to_R(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ], axis=1).reshape(-1, 3, 3)


def load_cameras(clip_dir) -> tuple[torch.Tensor, torch.Tensor]:
    """(E_w2c (T,4,4) float64, K (T,3,3) float64 in pixels at native 1280x720)."""
    ann = Path(clip_dir)
    P = np.load(ann / "poses.npy").astype(np.float64)
    E = np.zeros((len(P), 4, 4))
    E[:, :3, :3] = _quat_to_R(P[:, 3:7])
    E[:, :3, 3] = P[:, :3]
    E[:, 3, 3] = 1.0

    Kn = np.load(ann / "intrinsics.npy").astype(np.float64)
    W, H = 1280.0, 720.0
    K = np.zeros((len(Kn), 3, 3))
    K[:, 0, 0] = Kn[:, 0] * W
    K[:, 1, 1] = Kn[:, 1] * H
    K[:, 0, 2] = Kn[:, 2] * W
    K[:, 1, 2] = Kn[:, 3] * H
    K[:, 2, 2] = 1.0
    return torch.from_numpy(E), torch.from_numpy(K)


def _read_exr_inverse(raw: bytes) -> np.ndarray:
    """Single-channel EXR -> float32 array. OpenCV here is built without the EXR codec
    and returns an all-zero array instead of failing, so the read goes through OpenEXR."""
    import Imath
    import OpenEXR

    with tempfile.NamedTemporaryFile(suffix=".exr", delete=False) as t:
        t.write(raw)
        path = t.name
    try:
        f = OpenEXR.InputFile(path)
        hdr = f.header()
        dw = hdr["dataWindow"]
        W, H = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
        ch = list(hdr["channels"].keys())[0]
        arr = np.frombuffer(f.channel(ch, Imath.PixelType(Imath.PixelType.FLOAT)),
                            dtype=np.float32).reshape(H, W).copy()
        f.close()
    finally:
        os.unlink(path)
    return arr


def load_depth(clip_dir, indices) -> torch.Tensor:
    """(T,H,W) float32 depth in metres, 0 where invalid."""
    _, dz, _ = paths_for(clip_dir)
    out = []
    with zipfile.ZipFile(dz) as z:
        names = sorted(m for m in z.namelist() if m.endswith(".exr"))
        for i in indices:
            inv = _read_exr_inverse(z.read(names[i]))
            d = np.zeros_like(inv)
            ok = inv > 1e-6
            d[ok] = 1.0 / inv[ok]
            out.append(torch.from_numpy(d))
    return torch.stack(out)


def load_rgb(clip_dir, indices, size=None) -> torch.Tensor:
    """(T,3,H,W) float32 RGB in [0,1], optionally resized to (W,H)."""
    import cv2

    ann, _, mp4 = paths_for(clip_dir)
    vmap = _video_frame_indices(str(ann))
    want = [vmap[i] for i in indices]
    need, got, k = set(want), {}, 0

    cap = cv2.VideoCapture(str(mp4))
    last = max(need)
    while k <= last:
        ok, fr = cap.read()
        if not ok:
            break
        if k in need:
            if size is not None:
                fr = cv2.resize(fr, size, interpolation=cv2.INTER_AREA)
            got[k] = torch.from_numpy(
                np.ascontiguousarray(fr[:, :, ::-1]).astype(np.float32) / 255.0).permute(2, 0, 1)
        k += 1
    cap.release()
    if len(got) < len(need):
        raise RuntimeError(f"{mp4.name}: decoded {len(got)}/{len(need)} frames")
    return torch.stack([got[i] for i in want])


def load_static_mask(clip_dir, indices, size=None) -> torch.Tensor:
    """(T,H,W) float32, 1 = static. SpatialVID ships dynamic masks as per-frame CSR."""
    from scipy.sparse import csr_matrix

    z = np.load(Path(clip_dir) / "dyn_masks.npz")
    shape = tuple(int(v) for v in z["shape"])
    out = []
    for i in indices:
        m = csr_matrix((z[f"f_{i}_data"], z[f"f_{i}_indices"], z[f"f_{i}_indptr"]),
                       shape=shape).toarray()
        t = torch.from_numpy((m > 0).astype(np.float32))[None, None]
        if size is not None:
            t = torch.nn.functional.interpolate(t, size=(size[1], size[0]), mode="nearest")
        out.append(1.0 - t[0, 0])
    return torch.stack(out)


def window_indices(num_frames: int, window: int, stride: int) -> list[list[int]]:
    """Contiguous annotation-index windows. `window` should be 4n+1 for Wan's frame rule."""
    if num_frames < window:
        return []
    return [list(range(s, s + window)) for s in range(0, num_frames - window + 1, stride)]

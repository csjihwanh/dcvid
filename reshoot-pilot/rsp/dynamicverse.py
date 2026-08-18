"""DynamicVerse clip discovery, metadata and window extraction.

Only clips carrying `camera.npz` are usable here: the experiment reshoots along a
supplied camera trajectory, so a clip without cameras has no C_GT. In the full release
that is DAVIS, MOSE, SAV, VOST, dynpose-100k, spring, uvo and youtube_vis; MVS-Synth,
dynamic_replica and point_odyssey ship rgb/depth/masks but no camera.npz and are
skipped with a counted reason rather than silently.

`discover_clips` below is the serial reference implementation, kept for small scans and
tests. scripts/build_index.py does the real scan in a process pool -- the full release
is ~84k clips on a saturated GPFS mount, where a serial walk is entirely IO-blocked.

All camera matrices leave this module as **world-to-camera** (see rsp.conventions).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .conventions import DEPTH_PNG_TO_METRES, pose_convention_for, to_w2c

DEFAULT_ROOT = Path("/home/jovyan/data/csjihwanh/dataset/dynamicverse")
SUBSETS_WITH_CAMERAS = ("DAVIS", "MOSE", "SAV", "VOST", "dynpose-100k",
                        "spring", "uvo", "youtube_vis")


@dataclass
class ClipMeta:
    clip_id: str          # "<subset>/<name>", unique across the dataset
    subset: str
    path: str
    num_frames: int
    height: int
    width: int
    caption: str

    def to_json(self) -> dict:
        return asdict(self)


def read_caption(clip_dir: Path) -> str:
    """Scene caption. DynamicVerse stores several; the scene-level one is the prompt."""
    p = clip_dir / "captions" / "scene_caption.json"
    if p.is_file():
        try:
            return json.loads(p.read_text()).get("caption", "").strip()
        except json.JSONDecodeError:
            return ""
    return ""


def discover_clips(root: Path = DEFAULT_ROOT, subsets=SUBSETS_WITH_CAMERAS,
                   min_frames: int = 8) -> tuple[list[ClipMeta], dict[str, int]]:
    """Every clip with camera.npz, rgb/, depths/ and a caption. Also returns reject counts."""
    clips: list[ClipMeta] = []
    rejects: dict[str, int] = {}

    def reject(reason: str) -> None:
        rejects[reason] = rejects.get(reason, 0) + 1

    for subset in subsets:
        sub_dir = root / subset
        if not sub_dir.is_dir():
            reject(f"missing subset {subset}")
            continue
        for clip_dir in sorted(p for p in sub_dir.iterdir() if p.is_dir()):
            if not (clip_dir / "camera.npz").is_file():
                reject("no camera.npz")
                continue
            rgb = sorted((clip_dir / "rgb").glob("*")) if (clip_dir / "rgb").is_dir() else []
            dep = sorted((clip_dir / "depths").glob("*.png")) if (clip_dir / "depths").is_dir() else []
            if len(rgb) < min_frames:
                reject("too few rgb frames")
                continue
            if len(dep) != len(rgb):
                reject("rgb/depth count mismatch")
                continue
            caption = read_caption(clip_dir)
            if not caption:
                reject("no scene caption")
                continue
            try:
                cam = np.load(clip_dir / "camera.npz")
                n_pose = cam["poses"].shape[0]
            except Exception:                                      # noqa: BLE001
                reject("unreadable camera.npz")
                continue
            if n_pose != len(rgb):
                reject("pose/frame count mismatch")
                continue
            with Image.open(rgb[0]) as im:
                w, h = im.size
            clips.append(ClipMeta(f"{subset}/{clip_dir.name}", subset, str(clip_dir),
                                  len(rgb), h, w, caption))
    return clips, rejects


def load_cameras(clip_dir: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """(E_w2c (T,4,4) float64, K (T,3,3) float64) for a clip."""
    cam = np.load(Path(clip_dir) / "camera.npz")
    poses = torch.from_numpy(np.asarray(cam["poses"])).double()
    K = torch.from_numpy(np.asarray(cam["intrinsics"])).double()
    if K.dim() == 2:
        # dynpose-100k stores one shared intrinsic matrix instead of one per frame
        K = K[None].expand(poses.shape[0], 3, 3).contiguous()
    return to_w2c(poses, pose_convention_for(clip_dir)), K


def load_depth(clip_dir: Path, indices) -> torch.Tensor:
    """(T,H,W) float32 metric depth in metres."""
    files = sorted((Path(clip_dir) / "depths").glob("*.png"))
    out = []
    for i in indices:
        arr = np.array(Image.open(files[i])).astype(np.float32) * DEPTH_PNG_TO_METRES
        out.append(torch.from_numpy(arr))
    return torch.stack(out)


def load_rgb(clip_dir: Path, indices, size=None) -> torch.Tensor:
    """(T,3,H,W) float32 RGB in [0,1], optionally resized to (W,H)."""
    files = sorted((Path(clip_dir) / "rgb").glob("*"))
    out = []
    for i in indices:
        im = Image.open(files[i]).convert("RGB")
        if size is not None:
            im = im.resize(size, Image.BICUBIC)
        arr = np.asarray(im).astype(np.float32) / 255.0
        out.append(torch.from_numpy(arr).permute(2, 0, 1))
    return torch.stack(out)


def window_indices(num_frames: int, window: int, stride: int) -> list[list[int]]:
    """Contiguous frame windows. `window` should be 4n+1 to satisfy Wan's frame_num rule."""
    if num_frames < window:
        return []
    return [list(range(s, s + window)) for s in range(0, num_frames - window + 1, stride)]

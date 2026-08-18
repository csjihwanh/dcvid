"""One loading interface over both corpora, dispatched by clip layout.

Windows in the index carry a `path`; DynamicVerse clips hold camera.npz, SpatialVID
clips hold poses.npy. That is enough to route, so an index can mix the two corpora and
the training step never has to know which one a window came from.

Every function here matches the rsp.dynamicverse signature it replaces, and every camera
matrix returned is world-to-camera.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from . import dynamicverse as _dv
from . import spatialvid as _sv

SPATIALVID = "spatialvid"
DYNAMICVERSE = "dynamicverse"


@lru_cache(maxsize=65536)
def source_of(clip_dir: str) -> str:
    p = Path(clip_dir)
    if (p / "poses.npy").is_file():
        return SPATIALVID
    if (p / "camera.npz").is_file():
        return DYNAMICVERSE
    raise FileNotFoundError(f"no camera.npz or poses.npy under {clip_dir}")


def _mod(clip_dir):
    return _sv if source_of(str(clip_dir)) == SPATIALVID else _dv


def load_cameras(clip_dir):
    return _mod(clip_dir).load_cameras(clip_dir)


def load_depth(clip_dir, indices):
    return _mod(clip_dir).load_depth(clip_dir, indices)


def load_rgb(clip_dir, indices, size=None):
    return _mod(clip_dir).load_rgb(clip_dir, indices, size=size)


def read_caption(clip_dir) -> str:
    return _mod(clip_dir).read_caption(Path(clip_dir))

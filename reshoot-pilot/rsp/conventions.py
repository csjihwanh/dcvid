"""Camera conventions, stated once and enforced everywhere.

THE CONVENTION USED THROUGHOUT THIS REPO
----------------------------------------
Every camera matrix that crosses a module boundary in `rsp` is a **world-to-camera
(w2c) 4x4 matrix**, named `E`, laid out as

    E = [[R, t],
         [0, 1]]          X_cam = R @ X_world + t

so the camera centre in world coordinates is  C = -R^T t.

`rsp` never passes a bare 4x4 around without saying which of the two it is: helpers
below convert explicitly and are the only sanctioned way to flip direction.

DYNAMICVERSE ON DISK
--------------------
`camera.npz` stores `poses` (T,4,4) and `intrinsics` (T,3,3). The array is named
"poses", which in most codebases means camera-to-world -- but that is a naming
convention, not a guarantee, so `scripts/test_conventions.py` decides it empirically
by photometric reprojection on static pixels rather than trusting the name. The
resolved answer is recorded in DYNAMICVERSE_POSES_ARE and asserted by the unit test,
so a future dataset revision that flips the convention fails loudly instead of
silently training on mirrored trajectories.

Depth on disk is a 16-bit PNG in millimetres (README says "16-bit PNG, Metric
Scale"); DEPTH_PNG_TO_METRES converts it.
"""
from __future__ import annotations

import torch

# Resolved empirically by scripts/test_conventions.py -- see that script's report.
#
# THE CONVENTION IS NOT UNIFORM ACROSS DYNAMICVERSE. Photometric reprojection on static
# pixels votes decisively c2w for DAVIS, SAV, MOSE, VOST, uvo, youtube_vis and spring,
# but dynpose-100k votes 28:7 the other way (frame gap 8, discrimination ratio > 1.25).
# dynpose-100k is also the only subset storing 3x4 poses and a single shared intrinsic
# matrix, so it is plainly a different export path. Treating it as c2w would invert the
# trajectory of 95% of the corpus while every assertion still passed.
DYNAMICVERSE_POSES_ARE = "c2w"                     # default / all other subsets
POSE_CONVENTION_BY_SUBSET = {"dynpose-100k": "w2c"}


def pose_convention_for(clip_dir) -> str:
    """Convention for a clip, keyed on its subset directory name."""
    from pathlib import Path as _P
    subset = _P(clip_dir).resolve().parent.name
    return POSE_CONVENTION_BY_SUBSET.get(subset, DYNAMICVERSE_POSES_ARE)

DEPTH_PNG_TO_METRES = 1.0 / 1000.0


def promote_to_4x4(E: torch.Tensor) -> torch.Tensor:
    """Accept (...,3,4) or (...,4,4) and return (...,4,4).

    DynamicVerse is not uniform: DAVIS/SAV/MOSE/VOST/uvo/youtube_vis/spring store 4x4
    poses, while dynpose-100k stores the 3x4 block with the [0,0,0,1] row implied.
    Both mean the same rigid transform, so they are normalised here rather than being
    rejected as malformed.
    """
    assert E.shape[-2:] in ((3, 4), (4, 4)), f"expected (...,3,4) or (...,4,4), got {tuple(E.shape)}"
    if E.shape[-2] == 4:
        return E
    bottom = torch.zeros(*E.shape[:-2], 1, 4, device=E.device, dtype=E.dtype)
    bottom[..., 0, 3] = 1.0
    return torch.cat([E, bottom], dim=-2)


def invert_rigid(E: torch.Tensor) -> torch.Tensor:
    """Invert a batch of rigid 4x4 transforms without a general matrix inverse.

    Works for (...,4,4). For E = [R|t], E^-1 = [R^T | -R^T t].
    """
    assert E.shape[-2:] == (4, 4), f"expected (...,4,4), got {tuple(E.shape)}"
    R = E[..., :3, :3]
    t = E[..., :3, 3]
    Rt = R.transpose(-1, -2)
    out = torch.zeros_like(E)
    out[..., :3, :3] = Rt
    out[..., :3, 3] = -torch.einsum("...ij,...j->...i", Rt, t)
    out[..., 3, 3] = 1.0
    return out


def to_w2c(E: torch.Tensor, source: str) -> torch.Tensor:
    """Normalise a batch of camera matrices to world-to-camera."""
    E = promote_to_4x4(E)
    if source == "w2c":
        return E
    if source == "c2w":
        return invert_rigid(E)
    raise ValueError(f"source must be 'c2w' or 'w2c', got {source!r}")


def apply_pose_scale(E_w2c: torch.Tensor, scale: float) -> torch.Tensor:
    """Rescale a world-to-camera trajectory by `scale`, acting on the camera path.

    Scaling must be applied to the camera centres, not to the raw w2c translation: for
    (R, t) the centre is C = -R^T t, so a path scaled by s needs t' = s t with R fixed.
    Used to convert dynpose-100k's COLMAP-gauge poses into the clip's metric scale, which
    is recovered per clip by scripts/qc_scan.py.
    """
    if scale == 1.0:
        return E_w2c
    out = E_w2c.clone()
    out[..., :3, 3] = out[..., :3, 3] * scale
    return out


def camera_centres(E_w2c: torch.Tensor) -> torch.Tensor:
    """World-space camera centres C = -R^T t from world-to-camera matrices. (...,3)"""
    R = E_w2c[..., :3, :3]
    t = E_w2c[..., :3, 3]
    return -torch.einsum("...ji,...j->...i", R, t)


def relative_to_first(E_w2c: torch.Tensor) -> torch.Tensor:
    """Delta_t = E_t @ E_0^-1, the motion of the camera relative to frame 0.

    This is the quantity used to retarget a DynamicVerse trajectory into VGGT's
    coordinate frame (section 10): absolute matrices from two different
    reconstructions are not comparable, but their relative motion is.
    """
    E0_inv = invert_rigid(E_w2c[..., :1, :, :])
    return E_w2c @ E0_inv


def retarget_trajectory(E_gt_w2c: torch.Tensor, E0_vggt_w2c: torch.Tensor) -> torch.Tensor:
    """E'_t = Delta E_t^GT @ E_0^VGGT, with Delta E_t^GT = E_t^GT (E_0^GT)^-1.

    Guarantees E'_0 == E_0^VGGT exactly (up to float error), so the reshoot starts
    from the reconstructed initial camera instead of an incompatible absolute frame.

    E_gt_w2c   (T,4,4) world-to-camera, DynamicVerse
    E0_vggt_w2c (4,4)  world-to-camera, VGGT frame 0
    """
    assert E_gt_w2c.dim() == 3 and E_gt_w2c.shape[-2:] == (4, 4)
    assert E0_vggt_w2c.shape == (4, 4)
    delta = relative_to_first(E_gt_w2c)
    return delta @ E0_vggt_w2c


def geodesic_angle(R_a: torch.Tensor, R_b: torch.Tensor) -> torch.Tensor:
    """SO(3) geodesic distance theta(R_a^T R_b) in radians.

    Mathematically arccos((tr-1)/2), but computed as atan2(sin, cos). Backing the
    arccos argument off the domain edge to avoid NaN -- the usual fix -- imposes a
    floor on the result: arccos(1 - 1e-7) is 0.026 degrees, which is the same order
    as the per-frame rotation of a slow camera and would bias every motion score
    upward. atan2 is exact at 0, stable near pi, and needs no clamp.
    """
    R = R_a.transpose(-1, -2) @ R_b
    cos = (R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2] - 1.0) * 0.5
    sin = 0.5 * torch.stack([R[..., 2, 1] - R[..., 1, 2],
                             R[..., 0, 2] - R[..., 2, 0],
                             R[..., 1, 0] - R[..., 0, 1]], dim=-1).norm(dim=-1)
    return torch.atan2(sin, cos)

"""Per-window camera-motion scores used to split DynamicVerse into LOW and HIGH.

Three numbers per window (section 6):

    d_trans      mean_t ||C_t - C_{t-1}||                      metres
    d_rot        mean_t theta(R_{t-1}^T R_t)                    radians
    d_trans_norm d_trans / median(depth)                        dimensionless

d_trans_norm is the one the split should key on. Raw translation is not comparable
across clips: half a metre of dolly is a large move in a room and nothing at all on
a highway, and DynamicVerse mixes both. Dividing by median scene depth turns the
translation into roughly "fraction of the scene distance travelled per frame",
which is what actually governs how much parallax the reshoot has to invent.

The combined score adds rotation on the same footing by converting radians into the
translation-equivalent arc they sweep at the median scene depth -- the same
normalisation used in the reshoot departure metric, so a pure pan and a pure dolly
of equal visual effect score equally.
"""
from __future__ import annotations

import torch

from .conventions import camera_centres, geodesic_angle


def window_motion(E_w2c: torch.Tensor, depth_median: float | None = None) -> dict:
    """Camera-motion statistics for one window of world-to-camera matrices (T,4,4)."""
    assert E_w2c.dim() == 3 and E_w2c.shape[0] >= 2, "need at least two frames"
    C = camera_centres(E_w2c)
    R = E_w2c[:, :3, :3]

    step = (C[1:] - C[:-1]).norm(dim=-1)                       # (T-1,)
    d_trans = float(step.mean())

    ang = geodesic_angle(R[:-1], R[1:])                        # (T-1,) radians
    d_rot = float(ang.mean())

    # Total displacement between the first and last camera, which distinguishes a
    # camera that travels from one that jitters in place with the same step size.
    net_disp = float((C[-1] - C[0]).norm())
    net_rot = float(geodesic_angle(R[0:1], R[-1:])[0])

    out = {
        "d_trans": d_trans,
        "d_rot": d_rot,
        "d_rot_deg": float(torch.rad2deg(torch.tensor(d_rot))),
        "net_disp": net_disp,
        "net_rot_deg": float(torch.rad2deg(torch.tensor(net_rot))),
        "max_step": float(step.max()),
    }

    if depth_median is not None and depth_median > 1e-6:
        out["depth_median"] = float(depth_median)
        out["d_trans_norm"] = d_trans / depth_median
        # rotation expressed as the arc it sweeps at the scene distance, so the two
        # terms are in the same units and can be added without an arbitrary weight
        out["d_rot_arc_norm"] = d_rot
        out["motion_score"] = out["d_trans_norm"] + d_rot
    else:
        out["depth_median"] = None
        out["d_trans_norm"] = None
        out["d_rot_arc_norm"] = None
        out["motion_score"] = None
    return out


def quantile_thresholds(scores, low_q: float, high_q: float) -> tuple[float, float]:
    """Absolute thresholds at the requested quantiles of the observed distribution."""
    t = torch.tensor(sorted(float(s) for s in scores), dtype=torch.float64)
    return float(torch.quantile(t, low_q)), float(torch.quantile(t, high_q))

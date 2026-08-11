"""Frozen VGGT-Omega wrapper + DynamicVerse->VGGT trajectory retargeting (sections 9, 10)."""
from __future__ import annotations

import torch
import torch.nn as nn

from vggt_omega.models import VGGTOmega
from vggt_omega.utils.pose_enc import encoding_to_camera

from .conventions import relative_to_first, retarget_trajectory

DEFAULT_VGGT_CKPT = "/home/jovyan/data-1/csjihwanh/vggt-omega/checkpoints/vggt_omega_1b_512.pt"


class FrozenVGGT(nn.Module):
    """VGGT-Omega with every parameter frozen -- but never called under no_grad.

    Section 9 is explicit: the parameters must not train, yet d(P_4D)/d(V_mid) has to
    be nonzero, which is exactly `requires_grad_(False)` on parameters plus a normal
    (grad-enabled) forward. Wrapping the call in no_grad would satisfy the first and
    destroy the second.
    """

    def __init__(self, checkpoint: str = DEFAULT_VGGT_CKPT, device="cuda"):
        super().__init__()
        self.model = VGGTOmega().eval()
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        self.model = self.model.to(device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.n_params = sum(p.numel() for p in self.model.parameters())
        self.n_trainable = sum(int(p.requires_grad) for p in self.model.parameters())

    def forward(self, video: torch.Tensor):
        """video (S,3,H,W) in [0,1] -> dict with depth (S,H,W), extrinsics/intrinsics (S,3,4)/(S,3,3)."""
        pred = self.model(video)
        depth = pred["depth"]                                    # (1,S,H,W,1)
        pose_enc = pred["pose_enc"]
        extrinsics, intrinsics = encoding_to_camera(pose_enc, pred["images"].shape[-2:])
        return {
            "depth": depth[0, ..., 0],                           # (S,H,W)
            "depth_raw": depth,
            "pose_enc": pose_enc,
            "extrinsics": extrinsics[0],                         # (S,3,4) world-to-camera
            "intrinsics": intrinsics[0],                         # (S,3,3)
            "images": pred["images"],
        }


def to_4x4(E34: torch.Tensor) -> torch.Tensor:
    """(...,3,4) -> (...,4,4) by appending [0,0,0,1]."""
    shape = E34.shape[:-2]
    bottom = torch.zeros(*shape, 1, 4, device=E34.device, dtype=E34.dtype)
    bottom[..., 0, 3] = 1.0
    return torch.cat([E34, bottom], dim=-2)


def metric_to_vggt_scale(depth_vggt: torch.Tensor, depth_dv: torch.Tensor) -> torch.Tensor:
    """s = median(D_VGGT) / median(D_DynamicVerse).

    DynamicVerse depth is metric (metres); VGGT's reconstruction is fixed only up to an
    arbitrary per-clip scale. Rotations transfer between the two frames unchanged, but a
    translation does not: transplanting a 0.5 m DynamicVerse baseline as "0.5 VGGT units"
    silently rescales the whole reshoot by an arbitrary factor. Matching the median depths
    puts the GT translation into VGGT units before it is applied.
    """
    med_v = depth_vggt.median()
    med_d = depth_dv.median()
    return med_v / med_d.clamp(min=1e-6)


def target_trajectory(E_gt_w2c: torch.Tensor, E_vggt_w2c_34: torch.Tensor,
                      trans_scale: torch.Tensor | float = 1.0):
    """Retarget the DynamicVerse trajectory into VGGT's frame (section 10).

    E'_t = (E_t^GT (E_0^GT)^-1) E_0^VGGT, so E'_0 == E_0^VGGT and only the *relative*
    GT motion is transplanted. Absolute DynamicVerse matrices are meaningless in VGGT's
    reconstruction frame and must never be used directly.

    `trans_scale` converts the relative GT translation from metres into VGGT world units
    (see metric_to_vggt_scale). It multiplies only the translation block of Delta E: the
    rotation is scale-free, and scaling it would not even be a rotation any more.

    E_vggt_w2c_34 is NOT detached here. E_0^VGGT is the gauge the target trajectory is
    expressed in, and the same matrix is used to unproject the source geometry; cutting
    the gradient on one side but not the other lets the two drift apart, and it also
    severs part of the V_mid -> VGGT -> C'_t -> A chain that section 26 protects.

    Returns (R_new (S,3,3), t_new (S,3)) world-to-camera, ready for the splatter.
    """
    R0 = E_vggt_w2c_34[0, :3, :3].to(E_gt_w2c.dtype)
    t0 = E_vggt_w2c_34[0, :3, 3].to(E_gt_w2c.dtype)

    delta = relative_to_first(E_gt_w2c)
    dR = delta[:, :3, :3]
    s = trans_scale if torch.is_tensor(trans_scale) else torch.tensor(
        float(trans_scale), device=E_gt_w2c.device, dtype=E_gt_w2c.dtype)
    dt = delta[:, :3, 3] * s.to(delta.dtype)

    # [dR|dt] @ [R0|t0] written out. Building the 4x4 and assigning into a slice would
    # be an in-place write on a tensor the graph needs, which autograd rejects now that
    # E_0^VGGT is differentiable.
    R_new = dR @ R0
    t_new = torch.einsum("sij,j->si", dR, t0) + dt
    return R_new.contiguous(), t_new.contiguous()

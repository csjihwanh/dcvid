"""Frozen VGGT-Omega wrapper + DynamicVerse->VGGT trajectory retargeting (sections 9, 10)."""
from __future__ import annotations

import torch
import torch.nn as nn

from vggt_omega.models import VGGTOmega
from vggt_omega.utils.pose_enc import encoding_to_camera

from .conventions import retarget_trajectory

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


def target_trajectory(E_gt_w2c: torch.Tensor, E_vggt_w2c_34: torch.Tensor):
    """Retarget the DynamicVerse trajectory into VGGT's frame (section 10).

    E'_t = (E_t^GT (E_0^GT)^-1) E_0^VGGT, so E'_0 == E_0^VGGT and only the *relative*
    GT motion is transplanted. Absolute DynamicVerse matrices are meaningless in VGGT's
    reconstruction frame and must never be used directly.

    Returns (R_new (S,3,3), t_new (S,3)) as world-to-camera, ready for the splatter.
    """
    E0_vggt = to_4x4(E_vggt_w2c_34[:1])[0].to(E_gt_w2c.dtype)
    E_new = retarget_trajectory(E_gt_w2c, E0_vggt)
    return E_new[:, :3, :3].contiguous(), E_new[:, :3, 3].contiguous()

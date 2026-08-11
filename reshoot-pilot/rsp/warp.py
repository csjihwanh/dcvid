"""Differentiable unprojection + novel-camera soft splatting (section 11).

Adapted from the validated implementation in
`/home/jovyan/data-1/csjihwanh/vggt-omega/reshoot_grad_test.py`, which was already
shown end-to-end to carry gradient from a loss on the warped image back to the input
video, and to survive detaching the colour path (so the gradient genuinely travels
through the geometry, not through an RGB copy).

Changes made here, all additive:
  * returns a per-pixel alpha (accumulated splat weight) instead of only a scalar
    coverage number, because Role B conditions on the validity mask;
  * batched over frames with a shared code path;
  * no `.detach()` anywhere on the measured path.

Conventions: extrinsics are world-to-camera [R|t] (X_cam = R X_world + t), matching
both VGGT-Omega's output and rsp.conventions.
"""
from __future__ import annotations

import torch

BIG = 1.0e9


def unproject_to_world(depth: torch.Tensor, extrinsics: torch.Tensor,
                       intrinsics: torch.Tensor) -> torch.Tensor:
    """depth (S,H,W) -> world XYZ (S,H,W,3). extrinsics (S,3,4) w2c, intrinsics (S,3,3)."""
    S, H, W = depth.shape
    device, dtype = depth.device, depth.dtype

    ys, xs = torch.meshgrid(torch.arange(H, device=device, dtype=dtype),
                            torch.arange(W, device=device, dtype=dtype), indexing="ij")
    pix = torch.stack([xs, ys, torch.ones_like(xs)], -1).reshape(1, H * W, 3).expand(S, H * W, 3)

    K_inv = torch.linalg.inv(intrinsics)
    rays = torch.einsum("sij,spj->spi", K_inv, pix)
    cam_pts = rays * depth.reshape(S, H * W, 1)

    R = extrinsics[..., :3, :3]
    t = extrinsics[..., :3, 3]
    world = torch.einsum("sji,spj->spi", R, cam_pts - t[:, None, :])   # R^T (X - t)
    return world.reshape(S, H, W, 3)


def soft_splat(points, colors, R_new, t_new, K, H, W, sigma=1.1, tau_scale=0.02,
               radius=2, eps=1e-8):
    """Splat world points into one novel camera. Returns (img (3,H,W), alpha (H,W), uv).

    Continuous Gaussian footprints keep gradient flowing to the projected coordinates,
    and the soft depth weighting makes occlusion piecewise differentiable. No round(),
    no hard z-buffer selection, no numpy.
    """
    cam = points @ R_new.transpose(-1, -2) + t_new
    z = cam[:, 2]
    in_front = z > 1e-4
    z_safe = torch.clamp(z, min=1e-4)

    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    uv = torch.stack([fx * cam[:, 0] / z_safe + cx,
                      fy * cam[:, 1] / z_safe + cy], -1)
    if uv.requires_grad:
        uv.retain_grad()
    u, v = uv[:, 0], uv[:, 1]

    u0, v0 = torch.floor(u), torch.floor(v)
    n_pix = H * W
    idx_l, wsp_l, z_l = [], [], []
    for dv in range(-radius, radius + 1):
        for du in range(-radius, radius + 1):
            px, py = u0 + du, v0 + dv
            dxp, dyp = u - px, v - py
            wsp = torch.exp(-(dxp * dxp + dyp * dyp) / (2 * sigma * sigma))
            ok = in_front & (px >= 0) & (px < W) & (py >= 0) & (py < H)
            idx_l.append(torch.where(ok, (py * W + px).long(), torch.full_like(px, n_pix).long()))
            wsp_l.append(torch.where(ok, wsp, torch.zeros_like(wsp)))
            z_l.append(torch.where(ok, z, torch.full_like(z, BIG)))

    idx_all, wsp_all, z_all = torch.cat(idx_l), torch.cat(wsp_l), torch.cat(z_l)

    z_ref = torch.full((n_pix + 1,), BIG, device=points.device, dtype=points.dtype)
    z_ref = z_ref.scatter_reduce(0, idx_all, z_all, reduce="amin", include_self=False)
    tau = tau_scale * torch.clamp(z[in_front].mean() if in_front.any() else z.mean(), min=1e-3)
    dz = torch.clamp(z_all - z_ref[idx_all], min=0.0)
    w = wsp_all * torch.exp(-dz / tau)

    num = torch.zeros(n_pix + 1, 3, device=points.device, dtype=points.dtype)
    den = torch.zeros(n_pix + 1, device=points.device, dtype=points.dtype)
    num = num.index_add(0, idx_all, w[:, None] * colors.repeat((2 * radius + 1) ** 2, 1))
    den = den.index_add(0, idx_all, w)

    img = (num[:n_pix] / (den[:n_pix, None] + eps)).T.reshape(3, H, W)
    # A soft, differentiable occupancy: saturates once a pixel has collected roughly one
    # full-weight splat, so it reads as "was anything actually seen here", not as a
    # density. Hard thresholding here would cut the gradient the adapter needs.
    alpha = (1.0 - torch.exp(-den[:n_pix] / 0.5)).reshape(H, W)
    return img, alpha, uv


def render_anchor(video, world, R_new, t_new, K_new, sigma=1.1, tau_scale=0.02, radius=2,
                  detach_colors=False, detach_geometry=False):
    """Reshoot a whole clip. video (S,3,H,W) in [0,1]; world (S,H,W,3).

    R_new (S,3,3), t_new (S,3) world-to-camera for the target trajectory; K_new (S,3,3).
    Returns A (S,3,H,W), alpha (S,H,W), list of per-frame uv tensors.
    """
    S, _, H, W = video.shape
    frames, alphas, uvs = [], [], []
    for t in range(S):
        pts = world[t].reshape(-1, 3)
        cols = video[t].permute(1, 2, 0).reshape(-1, 3).to(pts.dtype)
        if detach_colors:
            cols = cols.detach()
        if detach_geometry:
            pts = pts.detach()
        img, alpha, uv = soft_splat(pts, cols, R_new[t], t_new[t], K_new[t], H, W,
                                    sigma=sigma, tau_scale=tau_scale, radius=radius)
        frames.append(img)
        alphas.append(alpha)
        uvs.append(uv)
    return torch.stack(frames), torch.stack(alphas), uvs

"""Unit tests for camera-matrix direction. Run before anything else.

The decisive test is empirical, not nominal: DynamicVerse calls its array "poses",
which usually means camera-to-world, but getting this backwards silently mirrors
every trajectory in the experiment. So we warp frame t into frame t+k using each
candidate convention and keep the one with the lower photometric error on static
pixels. A wrong convention inverts the camera motion and the error blows up.

    python scripts/test_conventions.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rsp.conventions import (  # noqa: E402
    DEPTH_PNG_TO_METRES,
    DYNAMICVERSE_POSES_ARE,
    camera_centres,
    geodesic_angle,
    invert_rigid,
    relative_to_first,
    retarget_trajectory,
    to_w2c,
)

ROOT = Path("/home/jovyan/data-1/csjihwanh/dataset/DynamicVerse")


# ------------------------------------------------------------------ algebraic tests


def test_invert_rigid():
    torch.manual_seed(0)
    q = torch.linalg.qr(torch.randn(5, 3, 3, dtype=torch.float64))[0]
    q = q * torch.sign(torch.linalg.det(q))[:, None, None]  # proper rotations
    E = torch.zeros(5, 4, 4, dtype=torch.float64)
    E[:, :3, :3] = q
    E[:, :3, 3] = torch.randn(5, 3, dtype=torch.float64)
    E[:, 3, 3] = 1.0
    err = (invert_rigid(E) @ E - torch.eye(4, dtype=torch.float64)).abs().max()
    assert err < 1e-10, f"invert_rigid round-trip error {err}"
    err2 = (invert_rigid(E) - torch.linalg.inv(E)).abs().max()
    assert err2 < 1e-10, f"invert_rigid disagrees with linalg.inv by {err2}"
    print(f"  invert_rigid                round-trip {err:.2e}, vs linalg.inv {err2:.2e}   OK")


def test_retarget_identity():
    """Section 10: E'_0 must equal E_0^VGGT, so frame 0 reshoots to identity."""
    torch.manual_seed(1)
    T = 7
    q = torch.linalg.qr(torch.randn(T, 3, 3, dtype=torch.float64))[0]
    q = q * torch.sign(torch.linalg.det(q))[:, None, None]
    E_gt = torch.zeros(T, 4, 4, dtype=torch.float64)
    E_gt[:, :3, :3] = q
    E_gt[:, :3, 3] = torch.randn(T, 3, dtype=torch.float64)
    E_gt[:, 3, 3] = 1.0

    qv = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))[0]
    qv = qv * torch.sign(torch.linalg.det(qv))
    E0_vggt = torch.eye(4, dtype=torch.float64)
    E0_vggt[:3, :3] = qv
    E0_vggt[:3, 3] = torch.randn(3, dtype=torch.float64)

    E_new = retarget_trajectory(E_gt, E0_vggt)
    err0 = (E_new[0] - E0_vggt).abs().max()
    assert err0 < 1e-10, f"E'_0 != E_0^VGGT (err {err0})"

    # The retargeted trajectory must reproduce the GT *relative* motion exactly.
    rel_gt = relative_to_first(E_gt)
    rel_new = relative_to_first(E_new)
    err_rel = (rel_gt - rel_new).abs().max()
    assert err_rel < 1e-9, f"relative motion not preserved (err {err_rel})"
    print(f"  retarget_trajectory         E'_0 err {err0:.2e}, relative-motion err {err_rel:.2e}   OK")


def test_geodesic_angle():
    axis = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    for deg in (0.0, 30.0, 90.0, 179.0):
        a = torch.deg2rad(torch.tensor(deg, dtype=torch.float64))
        R = torch.tensor([[torch.cos(a), -torch.sin(a), 0],
                          [torch.sin(a), torch.cos(a), 0],
                          [0, 0, 1]], dtype=torch.float64)
        got = torch.rad2deg(geodesic_angle(torch.eye(3, dtype=torch.float64), R))
        assert abs(got.item() - deg) < 1e-6, f"geodesic {got} != {deg}"
    print("  geodesic_angle              exact at 0/30/90/179 deg   OK")


# ------------------------------------------------------------- empirical convention


def load_clip(clip_dir: Path, idx: list[int]):
    cam = np.load(clip_dir / "camera.npz")
    poses = torch.from_numpy(cam["poses"]).double()
    K = torch.from_numpy(cam["intrinsics"]).double()
    rgb_files = sorted((clip_dir / "rgb").glob("*"))
    dep_files = sorted((clip_dir / "depths").glob("*.png"))
    msk_files = sorted((clip_dir / "mask").glob("*.png"))
    rgb, dep, msk = [], [], []
    for i in idx:
        rgb.append(torch.from_numpy(np.array(Image.open(rgb_files[i]).convert("RGB"))).double() / 255)
        dep.append(torch.from_numpy(np.array(Image.open(dep_files[i])).astype(np.float32)).double()
                   * DEPTH_PNG_TO_METRES)
        # masks ship as RGB PNGs; any nonzero channel marks a dynamic instance
        m = np.array(Image.open(msk_files[i])).astype(np.float32)
        if m.ndim == 3:
            m = m.max(axis=-1)
        msk.append(torch.from_numpy(m).double())
    return poses, K, torch.stack(rgb), torch.stack(dep), torch.stack(msk)


def reproject_error(poses, K, rgb, dep, msk, src, dst, convention):
    """Warp frame `src` into frame `dst` under `convention`; mean |error| on static px."""
    E = to_w2c(poses, convention)
    H, W = dep[0].shape
    vv, uu = torch.meshgrid(torch.arange(H, dtype=torch.float64),
                            torch.arange(W, dtype=torch.float64), indexing="ij")
    ones = torch.ones_like(uu)
    pix = torch.stack([uu + 0.5, vv + 0.5, ones], -1).reshape(-1, 3)          # (N,3)

    z = dep[0].reshape(-1)
    Ks, Kd = K[src], K[dst]
    X_cam = (torch.linalg.inv(Ks) @ pix.T).T * z[:, None]                     # (N,3)

    Rs, ts = E[src, :3, :3], E[src, :3, 3]
    X_world = (X_cam - ts) @ Rs                                              # R^T(X-t)
    Rd, td = E[dst, :3, :3], E[dst, :3, 3]
    X_dst = X_world @ Rd.T + td
    proj = (Kd @ X_dst.T).T
    zc = proj[:, 2]
    u = proj[:, 0] / zc.clamp(min=1e-6)
    v = proj[:, 1] / zc.clamp(min=1e-6)

    # static, in-front, in-bounds pixels only
    valid = (zc > 1e-3) & (z > 1e-3) & (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
    valid &= (msk[0].reshape(-1) == 0)
    if valid.sum() < 500:
        return float("nan"), int(valid.sum())

    gu = (u[valid] / (W - 1) * 2 - 1)
    gv = (v[valid] / (H - 1) * 2 - 1)
    grid = torch.stack([gu, gv], -1)[None, None]                              # (1,1,M,2)
    tgt = torch.nn.functional.grid_sample(
        rgb[1].permute(2, 0, 1)[None], grid, align_corners=True, mode="bilinear")
    tgt = tgt[0, :, 0].T                                                      # (M,3)
    err = (tgt - rgb[0].reshape(-1, 3)[valid]).abs().mean()
    return float(err), int(valid.sum())


def test_dynamicverse_convention(clips, gap):
    print(f"\n  photometric reprojection, frame t -> t+{gap}, static pixels only")
    print(f"  {'clip':<34} {'as c2w':>10} {'as w2c':>10}   verdict")
    votes = {"c2w": 0, "w2c": 0}
    for clip in clips:
        try:
            poses, K, rgb, dep, msk = load_clip(clip, [0, gap])
        except Exception as exc:                                   # noqa: BLE001
            print(f"  {clip.name:<34} skipped ({type(exc).__name__})")
            continue
        e_c2w, n = reproject_error(poses, K, rgb, dep, msk, 0, gap, "c2w")
        e_w2c, _ = reproject_error(poses, K, rgb, dep, msk, 0, gap, "w2c")
        if not (np.isfinite(e_c2w) and np.isfinite(e_w2c)):
            print(f"  {clip.name:<34} too few valid pixels ({n})")
            continue
        win = "c2w" if e_c2w < e_w2c else "w2c"
        # A near-static camera warps almost identically under either convention, so
        # its vote is noise. Only count clips where one convention is clearly better.
        ratio = max(e_c2w, e_w2c) / max(min(e_c2w, e_w2c), 1e-9)
        decisive = ratio > 1.10
        if decisive:
            votes[win] += 1
        print(f"  {clip.name:<34} {e_c2w:10.4f} {e_w2c:10.4f}   {win}"
              f"{'' if decisive else '   (ambiguous, not counted)'}")
    print(f"\n  decisive votes: {votes}")
    winner = max(votes, key=votes.get)
    assert votes[winner] > 0, "no clip produced a decisive comparison"
    assert votes[winner] > votes["w2c" if winner == "c2w" else "c2w"], (
        f"decisive votes are split {votes} -- the convention is not established")
    assert winner == DYNAMICVERSE_POSES_ARE, (
        f"empirical convention is {winner!r} but rsp.conventions declares "
        f"{DYNAMICVERSE_POSES_ARE!r} -- update the constant deliberately, do not "
        f"flip it without re-reading this report")
    print(f"  DynamicVerse 'poses' are {winner.upper()}  (matches rsp.conventions)   OK")
    return winner, votes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-clips", type=int, default=8)
    ap.add_argument("--gap", type=int, default=5)
    args = ap.parse_args()

    print("=" * 92)
    print("camera convention tests")
    print("=" * 92)
    print("\nalgebraic:")
    test_invert_rigid()
    test_retarget_identity()
    test_geodesic_angle()

    clips = sorted([p.parent for p in (ROOT / "DAVIS").glob("*/camera.npz")])[: args.num_clips]
    print("\nempirical (DynamicVerse DAVIS):")
    winner, votes = test_dynamicverse_convention(clips, args.gap)

    # sanity: camera centres should move smoothly, not jump
    poses = torch.from_numpy(np.load(clips[0] / "camera.npz")["poses"]).double()
    C = camera_centres(to_w2c(poses, winner))
    step = (C[1:] - C[:-1]).norm(dim=-1)
    print(f"\n  {clips[0].name}: inter-frame camera step  "
          f"mean {step.mean():.4f} m  max {step.max():.4f} m  "
          f"(smooth: max < 10x mean = {bool(step.max() < 10 * step.mean())})")

    print("\nALL CONVENTION TESTS PASSED")


if __name__ == "__main__":
    main()

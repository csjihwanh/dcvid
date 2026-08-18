"""Ground-truth self-consistency: does the GT pose actually move the camera the way we think?

No VGGT, no Wan. Only DynamicVerse's own RGB, depth, intrinsics and poses. Two questions:

  1. DIRECTION. For a clip where the camera physically travels forward, does the recovered
     trajectory move forward along the frame-0 viewing axis? A sign inversion here means
     the reshoot dollies backward when it should dolly in, which is exactly what a wrong
     c2w/w2c reading produces -- and it is invisible to a rotation-only check.

  2. REPROJECTION. Warp GT frame 0 into frame t's own camera using GT depth. It should
     reproduce GT frame t on static pixels. Whichever convention wins this is the correct
     one, decided on the dataset's own geometry rather than on VGGT's estimate.

Camera convention: extrinsics are world-to-camera, X_cam = R X_world + t, and the optical
axis is +Z in camera coordinates (OpenCV). Forward in world is therefore R^T [0,0,1].

    CUDA_VISIBLE_DEVICES=4 python scripts/check_gt_selfconsistency.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rsp.conventions import camera_centres, invert_rigid, promote_to_4x4  # noqa: E402
from rsp.dynamicverse import load_depth, load_rgb  # noqa: E402


def to_w2c_explicit(poses: torch.Tensor, source: str) -> torch.Tensor:
    E = promote_to_4x4(poses)
    return E if source == "w2c" else invert_rigid(E)


def forward_travel(E_w2c: torch.Tensor) -> tuple[float, float]:
    """Signed distance travelled along the frame-0 optical axis, and total path length."""
    C = camera_centres(E_w2c)
    fwd0 = E_w2c[0, :3, :3].transpose(-1, -2) @ torch.tensor(
        [0.0, 0.0, 1.0], dtype=E_w2c.dtype, device=E_w2c.device)
    along = float(torch.dot(C[-1] - C[0], fwd0))
    path = float((C[1:] - C[:-1]).norm(dim=-1).sum())
    return along, path


def warp_psnr(rgb, dep, K, E_w2c, src, dst):
    """Warp frame `src` into frame `dst`'s camera with GT depth; PSNR on landed pixels."""
    H, W = dep[src].shape
    vv, uu = torch.meshgrid(torch.arange(H, dtype=torch.float64),
                            torch.arange(W, dtype=torch.float64), indexing="ij")
    pix = torch.stack([uu + 0.5, vv + 0.5, torch.ones_like(uu)], -1).reshape(-1, 3)

    z = dep[src].reshape(-1)
    X_cam = (torch.linalg.inv(K[src]) @ pix.T).T * z[:, None]
    Rs, ts = E_w2c[src, :3, :3], E_w2c[src, :3, 3]
    X_world = (X_cam - ts) @ Rs
    Rd, td = E_w2c[dst, :3, :3], E_w2c[dst, :3, 3]
    X_dst = X_world @ Rd.T + td
    proj = (K[dst] @ X_dst.T).T
    zc = proj[:, 2]
    u = proj[:, 0] / zc.clamp(min=1e-6)
    v = proj[:, 1] / zc.clamp(min=1e-6)

    valid = (zc > 1e-3) & (z > 1e-3) & (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
    if int(valid.sum()) < 500:
        return float("nan"), 0.0
    grid = torch.stack([u[valid] / (W - 1) * 2 - 1, v[valid] / (H - 1) * 2 - 1], -1)[None, None]
    tgt = torch.nn.functional.grid_sample(rgb[dst].permute(2, 0, 1)[None].double(), grid,
                                          align_corners=True, mode="bilinear")[0, :, 0].T
    src_px = rgb[src].reshape(-1, 3)[valid].double()
    mse = float(((tgt - src_px) ** 2).mean())
    p = float("inf") if mse <= 1e-12 else 10.0 * float(np.log10(1.0 / mse))
    return p, float(valid.float().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path,
                    default=Path("/home/jovyan/data-1/csjihwanh/reshoot-pilot/configs/fixed_validation_samples.json"))
    ap.add_argument("--frames", type=int, default=17)
    ap.add_argument("--gap", type=int, default=8)
    args = ap.parse_args()

    fixed = json.loads(args.index.read_text())
    wins = fixed["high"]

    print("=" * 108)
    print("GT self-consistency: warp frame 0 -> frame t with GT depth + GT poses")
    print("=" * 108)
    print(f"\n{'clip':<28} {'as c2w':>9} {'as w2c':>9} | {'fwd travel c2w':>15} {'fwd travel w2c':>15}")

    votes = {"c2w": 0, "w2c": 0}
    rows = []
    for i, win in enumerate(wins):
        idx = win["frames"][: args.frames]
        try:
            rgb = load_rgb(win["path"], idx).permute(0, 2, 3, 1).double()
            dep = load_depth(win["path"], idx).double()
            cam = np.load(Path(win["path"]) / "camera.npz")
            poses = torch.from_numpy(np.asarray(cam["poses"])).double()[idx]
            K = torch.from_numpy(np.asarray(cam["intrinsics"])).double()
            if K.dim() == 2:
                K = K[None].expand(poses.shape[0], 3, 3)
            else:
                K = K[idx]
        except Exception as exc:                                    # noqa: BLE001
            print(f"  high{i} {win['clip_id']:<24} skipped ({type(exc).__name__})")
            continue

        res = {}
        for conv in ("c2w", "w2c"):
            E = to_w2c_explicit(poses, conv)
            p, _cov = warp_psnr(rgb, dep, K, E, 0, min(args.gap, len(idx) - 1))
            along, path = forward_travel(E)
            res[conv] = {"psnr": p, "along": along, "path": path}

        win_conv = "c2w" if res["c2w"]["psnr"] > res["w2c"]["psnr"] else "w2c"
        ratio = max(res["c2w"]["psnr"], res["w2c"]["psnr"]) - min(res["c2w"]["psnr"], res["w2c"]["psnr"])
        if ratio > 0.5:
            votes[win_conv] += 1
        print(f"  high{i} {win['clip_id']:<22} {res['c2w']['psnr']:9.2f} {res['w2c']['psnr']:9.2f} | "
              f"{res['c2w']['along']:+15.4f} {res['w2c']['along']:+15.4f}"
              f"{'' if ratio > 0.5 else '   (ambiguous)'}")
        rows.append({"clip": win["clip_id"], **{k: v for k, v in res.items()}})

    print(f"\n  decisive votes (PSNR gap > 0.5 dB): {votes}")
    print("\n  'fwd travel' is the signed displacement along the frame-0 optical axis.")
    print("  Positive = camera dollies INTO the scene. The two conventions give it")
    print("  opposite signs, so this column alone identifies a forward/backward inversion.")
    out = Path("/home/jovyan/data-1/csjihwanh/reshoot-pilot/outputs/gt_selfconsistency.json")
    out.write_text(json.dumps({"votes": votes, "rows": rows}, indent=2))
    print(f"\nreport: {out}")


if __name__ == "__main__":
    main()

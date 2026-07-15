#!/usr/bin/env python3
"""Geometric camera-adherence reward via VGGT-Omega (runs in cosmos-predict1 conda env).

For each item: estimate the generated video's per-frame camera poses with VGGT, then
measure how well they follow the INTENDED (target) camera trajectory that GEN3C was
conditioned on.

Both pose sequences are only defined up to a global similarity (scale+rigid) transform,
and GEN3C (y-up/z-forward) vs VGGT (OpenCV x-right/y-down/z-forward) differ by a basis
change. So we score with gauge/convention-robust quantities:
  * translation: Umeyama-align VGGT camera CENTERS onto the target centers (reflection
    allowed to absorb handedness), residual normalized by target motion magnitude.
  * rotation: compare the sequence of consecutive-frame relative-rotation ANGLES
    (geodesic magnitudes are invariant under global basis conjugation).

geo score in [0,1], higher = better adherence.

spec.json = {"items": [{"id": str, "frames": [path,...], "target_w2c": [[4x4],...] }, ...],
             "params": {...optional...}}
  target_w2c: list of 4x4 world-to-camera matrices, SAME length/order as `frames`.
out.json  = {"id": {"geo": float, "trans": float, "rot": float,
                    "trans_res": float, "rot_err_deg": float, "motion_mag": float}, ...}
"""
import os, sys, json, argparse, tempfile
import numpy as np

_DCVID = "/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid"
sys.path.insert(0, f"{_DCVID}/vggt-omega")

# ---------------- geometry helpers (self-contained) ----------------

def centers_from_w2c(w2c):
    """w2c: (N,4,4) -> camera centers (N,3): C = -R^T t."""
    R = w2c[:, :3, :3]
    t = w2c[:, :3, 3]
    return -np.einsum("nij,nj->ni", np.transpose(R, (0, 2, 1)), t)


def umeyama(src, dst, allow_reflection=True):
    """Similarity mapping src->dst (both (N,3)): dst ~ s R src + t. Returns (s,R,t,residual).
    residual = RMS of ||(s R src + t) - dst|| after fit."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    cov = D.T @ S / len(src)
    U, d, Vt = np.linalg.svd(cov)
    Rm = U @ Vt
    if not allow_reflection and np.linalg.det(Rm) < 0:
        U2 = U.copy(); U2[:, -1] *= -1; Rm = U2 @ Vt
    var_s = (S ** 2).sum() / len(src)
    s = float(np.trace(np.diag(d)) / var_s) if var_s > 1e-12 else 1.0
    t = mu_d - s * Rm @ mu_s
    aligned = (s * (Rm @ src.T).T) + t
    res = float(np.sqrt(((aligned - dst) ** 2).sum(1).mean()))
    return s, Rm, t, res


def rel_rot_angles(w2c):
    """Consecutive-frame relative rotation angles (deg), invariant to global conjugation."""
    R = w2c[:, :3, :3]
    angs = []
    for i in range(len(R) - 1):
        Rr = R[i + 1] @ R[i].T
        c = (np.trace(Rr) - 1.0) / 2.0
        angs.append(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))
    return np.array(angs)


def pad_w2c(ext):
    """ext: (N,3,4) or (N,4,4) -> (N,4,4)."""
    if ext.shape[1] == 4:
        return ext
    N = ext.shape[0]
    out = np.tile(np.eye(4, dtype=ext.dtype), (N, 1, 1))
    out[:, :3, :4] = ext
    return out


# ---------------- main ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--tau_trans", type=float, default=0.5,
                    help="translation residual (fraction of motion mag) giving score e^-1")
    ap.add_argument("--tau_rot", type=float, default=5.0,
                    help="rotation angle error (deg) giving score e^-1")
    ap.add_argument("--w_trans", type=float, default=0.7)
    ap.add_argument("--w_rot", type=float, default=0.3)
    ap.add_argument("--min_motion", type=float, default=1e-4,
                    help="if target center motion below this, geo is undefined -> 0.5 neutral")
    args = ap.parse_args()

    spec = json.load(open(args.spec))
    items = spec["items"]

    CKPT = f"{_DCVID}/vggt-omega/checkpoints/vggt_omega_1b_512.pt"
    import torch
    from vggt_omega.models import VGGTOmega
    import run_video

    model = VGGTOmega().eval()
    model.load_state_dict(torch.load(CKPT, map_location="cpu"))
    model = model.to("cuda")

    out = {}
    for it in items:
        frames = it["frames"]
        tgt = np.asarray(it["target_w2c"], dtype=np.float64)  # (N,4,4), aligned with frames
        assert len(tgt) == len(frames), f"{it['id']}: {len(tgt)} poses vs {len(frames)} frames"

        pred = run_video.run_model(frames, model, args.res)
        ext = np.asarray(pred["extrinsic"], dtype=np.float64)  # (N,3,4) w2c OpenCV
        pw = pad_w2c(ext)

        c_pred = centers_from_w2c(pw)
        c_tgt = centers_from_w2c(tgt)
        motion_mag = float(np.sqrt(((c_tgt - c_tgt.mean(0)) ** 2).sum(1).mean()))

        if motion_mag < args.min_motion:
            out[it["id"]] = {"geo": 0.5, "trans": 0.5, "rot": 0.5,
                             "trans_res": -1.0, "rot_err_deg": -1.0, "motion_mag": motion_mag}
            continue

        # translation: Umeyama-aligned center residual, normalized by target motion.
        _, _, _, res = umeyama(c_pred, c_tgt, allow_reflection=True)
        trans_res = res / (motion_mag + 1e-8)
        trans_score = float(np.exp(-trans_res / args.tau_trans))

        # rotation: compare consecutive relative-rotation-angle sequences.
        a_pred = rel_rot_angles(pw)
        a_tgt = rel_rot_angles(tgt)
        rot_err = float(np.abs(a_pred - a_tgt).mean()) if len(a_tgt) else 0.0
        rot_score = float(np.exp(-rot_err / args.tau_rot))

        geo = args.w_trans * trans_score + args.w_rot * rot_score
        out[it["id"]] = {"geo": geo, "trans": trans_score, "rot": rot_score,
                         "trans_res": trans_res, "rot_err_deg": rot_err, "motion_mag": motion_mag}
        print(f"[score_geo] {it['id']}: geo={geo:.3f} trans={trans_score:.3f}"
              f" rot={rot_score:.3f} (res={trans_res:.3f} rot_err={rot_err:.2f}deg"
              f" motion={motion_mag:.4f})", flush=True)

    json.dump(out, open(args.out, "w"))
    print(f"[score_geo] scored {len(items)} items -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

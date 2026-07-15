"""Measure video quality.

No-reference exposure stats (the "whity" question):
    python measure_quality.py VIDEO.mp4
    -> per-frame + mean brightness (luma), contrast (luma std), saturation, near-white %

Full-reference fidelity (only when a pixel-aligned GT exists, e.g. the recon/round-trip task):
    python measure_quality.py PRED.mp4 --ref GT.mp4
    -> adds SSIM / PSNR (and LPIPS if the `lpips` package is installed)

For a reshoot with a NOVEL camera there is no GT frame, so SSIM/PSNR are meaningless there
(the camera moved) -- use the no-reference stats and compare against the SOURCE clip's stats.
"""
import argparse, numpy as np, cv2, imageio.v3 as iio

def frames(p):
    return iio.imread(p, plugin="pyav")  # (T,H,W,3) uint8 RGB

def luma(f):  # Rec.601
    f = f.astype(np.float32)
    return 0.299*f[...,0] + 0.587*f[...,1] + 0.114*f[...,2]

def exposure_stats(v):
    out = []
    for f in v:
        L = luma(f); S = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)[...,1].astype(np.float32)
        near_white = float(((L > 200) & (S < 40)).mean() * 100)
        out.append((L.mean(), L.std(), S.mean(), near_white))
    return np.array(out)  # (T,4): brightness, contrast, saturation, near_white%

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--ref", default="", help="ground-truth mp4 for SSIM/PSNR (recon task only)")
    ap.add_argument("--every", type=int, default=10, help="sample every Nth frame")
    a = ap.parse_args()

    v = frames(a.video)[::a.every]
    st = exposure_stats(v)
    m = st.mean(0)
    print(f"\n== no-reference exposure ({a.video}) ==  [{len(v)} frames sampled]")
    print(f"  brightness (luma mean) : {m[0]:6.1f}   (real footage typically 100-140)")
    print(f"  contrast   (luma std)  : {m[1]:6.1f}   (punchy >70; washed/milky <45)")
    print(f"  saturation (HSV S)     : {m[2]:6.1f}   (vivid >55; drained <25)")
    print(f"  near-white %           : {m[3]:6.1f}")

    if a.ref:
        try:
            from skimage.metrics import structural_similarity as ssim
            from skimage.metrics import peak_signal_noise_ratio as psnr
        except Exception as e:
            print(f"\n[ref] scikit-image not available ({e}); skipping SSIM/PSNR"); return
        r = frames(a.ref)[::a.every]
        n = min(len(v), len(r))
        ss, ps = [], []
        for i in range(n):
            g1 = cv2.cvtColor(v[i], cv2.COLOR_RGB2GRAY)
            g2 = cv2.cvtColor(cv2.resize(r[i], (v[i].shape[1], v[i].shape[0])), cv2.COLOR_RGB2GRAY)
            ss.append(ssim(g2, g1)); ps.append(psnr(g2, g1))
        print(f"\n== full-reference vs {a.ref} ==  [{n} frames]")
        print(f"  SSIM : {np.mean(ss):.3f}   (1.0 = identical)")
        print(f"  PSNR : {np.mean(ps):.2f} dB")
        try:
            import torch, lpips
            loss = lpips.LPIPS(net='alex')
            def t(x): return torch.from_numpy(x).permute(2,0,1).unsqueeze(0).float()/127.5-1
            lp = [float(loss(t(v[i]), t(cv2.resize(r[i],(v[i].shape[1],v[i].shape[0]))))) for i in range(n)]
            print(f"  LPIPS: {np.mean(lp):.3f}   (0 = identical; perceptual)")
        except Exception:
            print("  LPIPS: (pip install lpips to enable)")

if __name__ == "__main__":
    main()

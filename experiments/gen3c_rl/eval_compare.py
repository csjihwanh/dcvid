#!/usr/bin/env python3
"""Compare two Flow-GRPO runs (A: HPS+geo, B: HPS-only).

Reads each run's train.log (one JSON record per iteration) and reports reward curves:
HPS mean/max and geo mean over iterations, plus a smoothed trend. Writes a summary
JSON and, if matplotlib is available, a PNG with reward-vs-iteration for both runs.

Usage:
  python eval_compare.py --run_a <dirA> --run_b <dirB> --out <out_dir>
"""
import argparse, os, json


def load_hist(run_dir):
    p = os.path.join(run_dir, "train.log")
    recs = []
    if os.path.exists(p):
        for line in open(p):
            line = line.strip()
            if line:
                try:
                    recs.append(json.loads(line))
                except Exception:
                    pass
    return recs


def smooth(xs, k=10):
    out = []
    for i in range(len(xs)):
        w = xs[max(0, i - k + 1):i + 1]
        out.append(sum(w) / len(w))
    return out


def summarize(recs, label):
    if not recs:
        return {"label": label, "n_iter": 0}
    hps = [r["R_hps_mean"] for r in recs if r.get("R_hps_mean") is not None]
    hpsmax = [r["R_hps_max"] for r in recs if r.get("R_hps_max") is not None]
    geo = [r["R_geo_mean"] for r in recs if r.get("R_geo_mean") is not None]
    first_k = max(1, len(hps) // 5)
    return {
        "label": label, "n_iter": len(recs),
        "hps_first": sum(hps[:first_k]) / first_k if hps else None,
        "hps_last": sum(hps[-first_k:]) / first_k if hps else None,
        "hps_delta": (sum(hps[-first_k:]) / first_k - sum(hps[:first_k]) / first_k) if hps else None,
        "hps_max_overall": max(hpsmax) if hpsmax else None,
        "geo_first": sum(geo[:first_k]) / first_k if geo else None,
        "geo_last": sum(geo[-first_k:]) / first_k if geo else None,
        "geo_delta": (sum(geo[-first_k:]) / first_k - sum(geo[:first_k]) / first_k) if geo else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_a", required=True, help="HPS+geo run dir")
    ap.add_argument("--run_b", required=True, help="HPS-only run dir")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ra, rb = load_hist(args.run_a), load_hist(args.run_b)
    sa, sb = summarize(ra, "A: HPS+geo"), summarize(rb, "B: HPS-only")
    summary = {"A_HPS+geo": sa, "B_HPS-only": sb}
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        for recs, lab, c in [(ra, "A: HPS+geo", "tab:blue"), (rb, "B: HPS-only", "tab:orange")]:
            if not recs:
                continue
            it = [r["iter"] for r in recs]
            hps = [r["R_hps_mean"] for r in recs]
            axes[0].plot(it, smooth(hps), label=lab, color=c)
            geo = [r.get("R_geo_mean") for r in recs]
            if any(g is not None for g in geo):
                geo = [g if g is not None else float("nan") for g in geo]
                axes[1].plot(it, smooth([0 if g != g else g for g in geo]), label=lab, color=c)
        axes[0].set_title("HPSv3 reward (mean, smoothed)"); axes[0].set_xlabel("iter"); axes[0].legend()
        axes[1].set_title("Geometric camera-adherence (mean, smoothed)"); axes[1].set_xlabel("iter"); axes[1].legend()
        fig.tight_layout()
        png = os.path.join(args.out, "compare.png")
        fig.savefig(png, dpi=110)
        print("wrote", png)
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()

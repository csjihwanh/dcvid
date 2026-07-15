#!/usr/bin/env python3
"""Combine HPSv3 + geometric rewards and select best-of-N per input for ReST.

reward = z(hps) + lambda_geo * z(geo)   (exp A: with_geo=1)
reward = z(hps)                          (exp B: with_geo=0)
where z(.) is per-round standardization (mean/std over all samples this round),
so the two reward terms are on comparable scales.

Selects the top-k samples per item_id by reward; writes selected.json for SFT.

Usage:
  python combine_select.py --rollouts round0/rollouts/rollouts.json \
     --hps hps.json --geo geo.json --with_geo 1 --lambda_geo 1.0 --topk 1 \
     --out selected.json
"""
import argparse, json
import statistics as st


def zscores(vals):
    xs = [v for v in vals if v is not None]
    if len(xs) < 2:
        return {i: 0.0 for i in range(len(vals))}
    mu = st.mean(xs)
    sd = st.pstdev(xs) or 1.0
    return {i: ((vals[i] - mu) / sd if vals[i] is not None else 0.0) for i in range(len(vals))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--hps", required=True)
    ap.add_argument("--geo", default="")
    ap.add_argument("--with_geo", type=int, default=1)
    ap.add_argument("--lambda_geo", type=float, default=1.0)
    ap.add_argument("--topk", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    samples = json.load(open(args.rollouts))["samples"]
    hps = json.load(open(args.hps))
    geo = json.load(open(args.geo)) if (args.with_geo and args.geo) else {}

    hps_vals = [hps.get(s["sample_id"], {}).get("hps") for s in samples]
    geo_vals = [geo.get(s["sample_id"], {}).get("geo") for s in samples]
    hz = zscores(hps_vals)
    gz = zscores(geo_vals) if args.with_geo else {i: 0.0 for i in range(len(samples))}

    for i, s in enumerate(samples):
        s["hps"] = hps_vals[i]
        s["geo"] = geo_vals[i] if args.with_geo else None
        s["reward"] = hz[i] + (args.lambda_geo * gz[i] if args.with_geo else 0.0)

    # group by item, pick top-k
    by_item = {}
    for s in samples:
        by_item.setdefault(s["item_id"], []).append(s)

    selected = []
    for iid, group in by_item.items():
        group.sort(key=lambda s: s["reward"], reverse=True)
        selected.extend(group[:args.topk])

    stats = {
        "n_samples": len(samples), "n_items": len(by_item), "n_selected": len(selected),
        "hps_mean": (st.mean([v for v in hps_vals if v is not None]) if any(hps_vals) else None),
        "geo_mean": (st.mean([v for v in geo_vals if v is not None]) if (args.with_geo and any(v is not None for v in geo_vals)) else None),
        "sel_hps_mean": (st.mean([s["hps"] for s in selected if s["hps"] is not None]) if selected else None),
        "sel_geo_mean": (st.mean([s["geo"] for s in selected if s.get("geo") is not None]) if (args.with_geo and selected) else None),
    }
    json.dump({"selected": selected, "stats": stats, "all_scored": samples}, open(args.out, "w"))
    print(f"[combine] {stats}", flush=True)
    print(f"[combine] wrote {len(selected)} selected -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

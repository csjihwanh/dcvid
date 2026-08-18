#!/usr/bin/env python3
"""Build a self-contained page showing pose-consistency failures and passes."""
from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path

import numpy as np

SRC = Path("/home/jovyan/data-1/csjihwanh/reshoot-pilot/outputs/pose_quality")
SCRATCH = Path("/tmp/claude-1002/-home-jovyan-data-1-csjihwanh/"
               "82d3ab92-d556-4a82-840b-3f77cd81f246/scratchpad")
OUT = SCRATCH / "pose_quality_page.html"
FF = "/home/jovyan/data-1/csjihwanh/.envs/lift4d/bin/ffmpeg"
ENC = SCRATCH / "pq_enc"


def shrink(src: Path, tag: str, width: int = 1360) -> str:
    ENC.mkdir(parents=True, exist_ok=True)
    dst = ENC / f"{tag}.mp4"
    subprocess.run([FF, "-y", "-loglevel", "error", "-i", str(src),
                    "-vf", f"scale={width}:-2", "-c:v", "libx264", "-profile:v", "high",
                    "-pix_fmt", "yuv420p", "-crf", "29", "-preset", "slow",
                    "-movflags", "+faststart", "-an", str(dst)], check=True)
    return "data:video/mp4;base64," + base64.b64encode(dst.read_bytes()).decode()


def main():
    d = json.loads((SRC / "pose_quality.json").read_text())
    p = np.array(d["all_psnr"], dtype=float)

    hist, edges = np.histogram(p, bins=16)
    payload = {
        "n": d["n_scored"],
        "pct": {str(q): float(np.percentile(p, q)) for q in (5, 10, 25, 50, 75, 90, 95)},
        "hist": {"counts": hist.tolist(), "edges": [round(float(e), 2) for e in edges]},
        "below14": int((p < 14).sum()), "below12": int((p < 12).sum()),
        "median_full": float(np.median([r["psnr_full"] for r in d["worst"] + d["best"]])),
        "groups": [],
    }
    for tag, key, label in (("bad", "worst", "Fails the check"),
                            ("good", "best", "Passes the check")):
        items = []
        for r in d[key]:
            items.append({
                "clip": r["clip_id"], "subset": r["subset"], "psnr": r["psnr_mean"],
                "psnr_full": r.get("psnr_full"), "static_frac": r.get("static_frac"),
                "depth_clipped": r.get("depth_clipped"),
                "coverage": r["coverage"], "path_len": r["path_len"],
                "net_disp": r["net_disp"], "straightness": r["straightness"],
                "fwd": r["fwd_travel"],
                "depth_first": r["depth_first"], "depth_last": r["depth_last"],
                "caption": r["caption"][:220],
                "video": shrink(SRC / r["video"], f"{r['video'][:-4]}"),
            })
        payload["groups"].append({"tag": tag, "label": label, "items": items})

    template = (SCRATCH / "pose_quality_template.html").read_text()
    OUT.write_text(template.replace("@@DATA@@", json.dumps(payload)))
    print("wrote", OUT, OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()

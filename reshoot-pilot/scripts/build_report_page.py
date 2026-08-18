#!/usr/bin/env python3
"""Build a self-contained HTML report of the pilot: metrics + H.264 videos inlined."""
from __future__ import annotations

import base64
import json
import re
import subprocess
from pathlib import Path

ROOT = Path("/home/jovyan/data-1/csjihwanh/reshoot-pilot")
SCRATCH = Path("/tmp/claude-1002/-home-jovyan-data-1-csjihwanh/"
               "82d3ab92-d556-4a82-840b-3f77cd81f246/scratchpad")
OUT = SCRATCH / "reshoot_pilot_report.html"
FF = "/home/jovyan/data-1/csjihwanh/.envs/lift4d/bin/ffmpeg"
ENC = SCRATCH / "report_vids"

RUNS = {
    "setting1": {"dir": "setting1_final_only_gpu01", "label": "Setting 1 — final only",
                 "wandb": "k4r93med", "stride": 1},
    "setting2": {"dir": "setting2_mixed_gpu23", "label": "Setting 2 — mixed mid+final",
                 "wandb": "dxhl4o6i", "stride": 2},
}
VAL_RE = re.compile(r"\[val step (\d+)\] (.*)")


def parse_val(log: Path, stride: int):
    """Validation lines -> rows keyed by HIGH step (setting 2's counter includes LOW steps)."""
    rows = []
    for line in log.read_text(errors="ignore").splitlines():
        m = VAL_RE.search(line)
        if not m:
            continue
        step = int(m.group(1))
        vals = dict(re.findall(r"(\w+)=([-\d.eE+]+)", m.group(2)))
        rows.append({"high_step": step // stride,
                     **{k: float(v) for k, v in vals.items()}})
    return rows


def shrink(src: Path, tag: str, width: int = 900) -> str:
    ENC.mkdir(parents=True, exist_ok=True)
    dst = ENC / f"{tag}.mp4"
    subprocess.run([FF, "-y", "-loglevel", "error", "-i", str(src),
                    "-vf", f"scale={width}:-2", "-c:v", "libx264", "-profile:v", "high",
                    "-pix_fmt", "yuv420p", "-crf", "28", "-preset", "slow",
                    "-movflags", "+faststart", "-an", str(dst)], check=True)
    return "data:video/mp4;base64," + base64.b64encode(dst.read_bytes()).decode()


def main():
    data = {"runs": {}, "videos": {}}
    for key, cfg in RUNS.items():
        rows = parse_val(ROOT / f"outputs/{key}.log", cfg["stride"])
        data["runs"][key] = {"label": cfg["label"], "wandb": cfg["wandb"], "rows": rows}
        vdir = sorted((ROOT / "outputs" / cfg["dir"] / "validation").glob("step_*"))[-1]
        for i in range(2):
            p = vdir / f"high{i}_comparison.mp4"
            if p.is_file():
                data["videos"][f"{key}_high{i}"] = shrink(p, f"{key}_high{i}")
        p = vdir / "low0_comparison.mp4"
        if p.is_file():
            data["videos"][f"{key}_low0"] = shrink(p, f"{key}_low0", width=760)

    grad = json.loads((ROOT / "reports/stage_de_gradient_verification.json").read_text())
    split = json.loads((ROOT / "data_index/camera_motion_stats.json").read_text())
    data["gradients"] = [g for g in grad["gradients"] if g.get("status") != "NO GRAD"]
    data["ablation"] = grad["ablation_detached_anchor"]
    data["splits"] = split["splits"]
    data["thresholds"] = split["thresholds"]

    template = (SCRATCH / "report_template.html").read_text()
    OUT.write_text(template.replace("@@DATA@@", json.dumps(data)))
    print("wrote", OUT, OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Corrected Cosmos3 camera_pose ORBIT generator (empirically calibrated).

Model frame (from single-axis probes):
  translation = [col0=forward(+approach), col1=vertical, col2=lateral]
  rotation 6D = R[:,0],R[:,1]; rotation about axis1 = YAW (strong), axis0=pitch, axis2=roll.

Orbit: camera arcs by theta about the vertical axis around a target `dist` ahead,
yawing to keep the target framed. col0/col2 give the arc translation; the 6D yaw
(which the model executes strongly) carries the visible turn.
"""
import argparse, json, math
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUTS = Path("/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid/cosmos/inputs")
PROMPTS = json.loads(Path("/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid/cosmos/prompts.json").read_text())


def orbit(n, dist, deg, sign=1.0, fwd=0.0):
    """Arc (yaw look-at + lateral) plus an optional forward dolly `fwd` (meters).

    The forward dolly (col0) is the model's most scene-robust motion: it makes
    the subject grow, so sparse/centered scenes (rocket, water) clearly move even
    when yaw alone reveals little against plain backgrounds.
    """
    poses = []
    for i in range(n):
        u = (i + 1) / n
        th = sign * math.radians(deg) * u
        c, s = math.cos(th), math.sin(th)
        col0 = dist * (1 - c) + fwd * u   # arc-forward + dolly
        col1 = 0.0                         # vertical
        col2 = -dist * s                   # lateral
        six = [c, 0.0, s, 0.0, 1.0, 0.0]   # yaw look-at
        poses.append([col0, col1, col2] + six)
    return poses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="*", default=list(PROMPTS))
    ap.add_argument("--frames", type=int, default=61)
    ap.add_argument("--dist", type=float, default=2.5)
    ap.add_argument("--deg", type=float, default=35.0)
    ap.add_argument("--fwd", type=float, default=0.0, help="forward dolly meters added on top of arc")
    ap.add_argument("--sign", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()

    action = orbit(args.frames - 1, args.dist, args.deg, args.sign, args.fwd)
    tp = HERE / "trajectories" / f"orbit2{args.suffix}.json"
    tp.write_text(json.dumps(action))
    print(f"wrote {tp} ({len(action)} poses, dist={args.dist} deg={args.deg} sign={args.sign})")
    for s in args.scenes:
        spec = {"name": f"cosmos3_{s}_orbit2{args.suffix}", "model_mode": "forward_dynamics",
                "domain_name": "camera_pose", "view_point": "ego_view", "action_path": str(tp),
                "action_chunk_size": len(action), "vision_path": str(INPUTS / f"{s}.png"),
                "prompt": PROMPTS[s], "fps": 30, "image_size": 480, "guidance": 1.0,
                "shift": 5.0, "num_steps": args.steps, "seed": 0}
        (HERE / "specs" / f"{s}_orbit2{args.suffix}.json").write_text(json.dumps(spec, indent=2))
    print("specs:", " ".join(f"dcvid_camera/specs/{s}_orbit2{args.suffix}.json" for s in args.scenes))


if __name__ == "__main__":
    main()

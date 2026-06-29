#!/usr/bin/env python
"""Generate Cosmos3 camera_pose orbit trajectories + inference specs.

9D pose per frame = [tx,ty,tz, R[:,0] (right), R[:,1] (down)] in OpenCV camera
convention (x-right, y-down, z-forward), camera-to-world, absolute, frame0 = origin/identity.
Calibrated from the bundled lighthouse example: +x translation => camera moves right.

Orbit: camera arcs around a target point at distance `dist` straight ahead (+z),
sweeping `deg` degrees about the world vertical axis while looking at the target.
"""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUTS = Path("/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid/cosmos/inputs")

PROMPTS = json.loads((Path("/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid/cosmos/prompts.json")).read_text())


def _norm(v):
    m = math.sqrt(sum(c * c for c in v))
    return [c / m for c in v]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _lookat_pose(C, T):
    world_up = (0.0, -1.0, 0.0)  # OpenCV: up is -y
    f = _norm([T[0] - C[0], T[1] - C[1], T[2] - C[2]])  # forward (z)
    right = _norm(_cross(world_up, f))                   # x
    down = _cross(f, right)                              # y
    return [C[0], C[1], C[2], right[0], right[1], right[2], down[0], down[1], down[2]]


def orbit(n_frames=61, dist=2.0, deg=40.0, amp=None):
    """9D pose sequence, frame0 = origin looking +z.

    Two modes:
      - circular (default): camera arcs on a circle of radius `dist` about a
        target at (0,0,dist), sweeping `deg` degrees. Has forward zoom-creep.
      - lateral arc (`amp` set): camera trucks sideways from x=0 to x=-amp at
        constant z=0, always looking at a target `dist` ahead. Max lateral
        parallax, no zoom-creep -> motion reads clearly even on flat backdrops.
    """
    T = (0.0, 0.0, dist)
    poses = []
    for i in range(n_frames):
        u = i / (n_frames - 1)
        if amp is not None:
            C = [-amp * u, 0.0, 0.0]
        else:
            th = math.radians(deg) * u
            C = [-dist * math.sin(th), 0.0, dist - dist * math.cos(th)]
        poses.append(_lookat_pose(C, T))
    return poses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="*", default=list(PROMPTS))
    ap.add_argument("--frames", type=int, default=61)
    ap.add_argument("--dist", type=float, default=2.0)
    ap.add_argument("--deg", type=float, default=40.0)
    ap.add_argument("--amp", type=float, default=None, help="lateral-arc amplitude (meters); enables lateral mode")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--suffix", default="")  # e.g. "_calib"
    args = ap.parse_args()

    traj_dir = HERE / "trajectories"
    spec_dir = HERE / "specs"
    traj_dir.mkdir(parents=True, exist_ok=True)
    spec_dir.mkdir(parents=True, exist_ok=True)

    poses = orbit(args.frames, args.dist, args.deg, args.amp)  # action chunk = frames-1
    action = poses[1:]  # 60 action steps drive frames 1..60 (frame0 = input image)
    traj_path = traj_dir / f"orbit{args.suffix}.json"
    traj_path.write_text(json.dumps(action))
    print(f"wrote {traj_path}  ({len(action)} poses, dist={args.dist} deg={args.deg})")

    specs = []
    for s in args.scenes:
        spec = {
            "name": f"cosmos3_{s}_orbit{args.suffix}",
            "model_mode": "forward_dynamics",
            "domain_name": "camera_pose",
            "view_point": "ego_view",
            "action_path": str(traj_path),
            "action_chunk_size": len(action),
            "vision_path": str(INPUTS / f"{s}.png"),
            "prompt": PROMPTS[s],
            "fps": 30,
            "image_size": 480,
            "guidance": 1.0,
            "shift": 5.0,
            "num_steps": args.steps,
            "seed": 0,
        }
        sp = spec_dir / f"{s}_orbit{args.suffix}.json"
        sp.write_text(json.dumps(spec, indent=2))
        specs.append(str(sp))
        print(f"  spec -> {sp}")
    print("SPECS:", " ".join(specs))


if __name__ == "__main__":
    main()

"""Freeze the validation set and the shared HIGH-batch order (sections 17, 21).

Both settings must see EXACTLY the same high-camera batches in the same order, so the
only difference between them is the extra LOW steps. That sequence is generated once,
here, and committed -- not re-sampled per run, where a differing dataloader seed would
confound the comparison it is meant to control.

    python scripts/make_fixed_val.py --high-steps 400
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

IDX = Path("/home/jovyan/data-1/csjihwanh/reshoot-pilot/data_index")
CFG = Path("/home/jovyan/data-1/csjihwanh/reshoot-pilot/configs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-val-low", type=int, nargs="+", default=[6])
    ap.add_argument("--n-val-high", type=int, nargs="+", default=[6])
    ap.add_argument("--high-steps", type=int, default=400)
    ap.add_argument("--low-steps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--index-dir", type=Path, nargs="+", default=None,
                    help="one or more index dirs; the validation set draws --n-val-high "
                         "clips from each, and the training order comes from the first")
    ap.add_argument("--corpus", nargs="+", default=None,
                    help="label per --index-dir, stored on each validation window so the "
                         "video spot-check can cover every corpus rather than whichever "
                         "one happens to sort first")
    ap.add_argument("--config-dir", type=Path, default=None)
    args = ap.parse_args()

    global IDX, CFG
    idx_dirs = [d.resolve() for d in (args.index_dir or [IDX])]
    IDX = idx_dirs[0]                    # the training order always comes from the first
    corpora = args.corpus or [d.name for d in idx_dirs]
    if len(corpora) != len(idx_dirs):
        ap.error("--corpus must give one label per --index-dir")
    if args.config_dir is not None:
        CFG = args.config_dir.resolve()
    CFG.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    def counts(ns):
        """One count per index dir; a single value is split as evenly as possible."""
        if len(ns) == len(idx_dirs):
            return ns
        if len(ns) != 1:
            ap.error("--n-val-high/--n-val-low take either one value or one per --index-dir")
        n, k = ns[0], len(idx_dirs)
        return [n // k + (1 if i < n % k else 0) for i in range(k)]

    def pick(name, ns):
        """Draw from every index dir, so the set is a union and not a concatenation of
        one corpus's head. Each corpus is sampled with its own RNG stream seeded from the
        shared seed, so adding a corpus does not reshuffle the clips already chosen for
        the others -- a val set stays comparable to the one before it."""
        out = []
        for d, label, n in zip(idx_dirs, corpora, counts(ns)):
            if n <= 0:
                continue
            items = json.loads((d / name).read_text())
            by_clip = {}
            for w in items:                      # one window per clip: distinct scenes
                by_clip.setdefault(w["clip_id"], w)
            chosen = sorted(by_clip.values(), key=lambda w: w["clip_id"])
            random.Random(f"{args.seed}:{label}").shuffle(chosen)
            for w in chosen[:n]:
                w["corpus"] = label
            out.extend(chosen[:n])
            print(f"  {label:24s} {name:22s} {min(n, len(chosen))} of {len(chosen)} clips")
        return out

    print("validation draw:")
    val_low = pick("low_camera_val.json", args.n_val_low)
    val_high = pick("high_camera_val.json", args.n_val_high)

    fixed = {
        "seed": args.seed,
        "low": [{"clip_id": w["clip_id"], "start": w["start"], "path": w["path"],
                 "frames": w["frames"], "caption": w["caption"],
                 "pose_scale": w.get("pose_scale", 1.0), "corpus": w.get("corpus"),
                 "motion_score": w["motion_score"]} for w in val_low],
        "high": [{"clip_id": w["clip_id"], "start": w["start"], "path": w["path"],
                  "frames": w["frames"], "caption": w["caption"],
                  "pose_scale": w.get("pose_scale", 1.0), "corpus": w.get("corpus"),
                  "motion_score": w["motion_score"]} for w in val_high],
    }
    (CFG / "fixed_validation_samples.json").write_text(json.dumps(fixed, indent=1))

    # deterministic HIGH order, shared by both settings
    high_train = json.loads((IDX / "high_camera_train.json").read_text())
    low_train = json.loads((IDX / "low_camera_train.json").read_text())
    rng_h = random.Random(args.seed + 1)
    rng_l = random.Random(args.seed + 2)
    high_order = [rng_h.randrange(len(high_train)) for _ in range(args.high_steps)]
    low_order = [rng_l.randrange(len(low_train)) for _ in range(args.low_steps)]

    (CFG / "shared_batch_order.json").write_text(json.dumps({
        "seed": args.seed,
        "note": "Identical HIGH sequence for setting1 and setting2 (section 17). "
                "Setting 2 interleaves LOW steps between them; the HIGH updates and "
                "their order are byte-identical across the two runs.",
        "high_steps": args.high_steps, "low_steps": args.low_steps,
        "high_index_order": high_order, "low_index_order": low_order,
        "n_high_pool": len(high_train), "n_low_pool": len(low_train),
    }, indent=1))

    print(f"fixed validation: {len(val_low)} LOW + {len(val_high)} HIGH clips")
    for w in val_low:
        print(f"  LOW   {w['clip_id']:<34} score {w['motion_score']:.4f}")
    for w in val_high:
        print(f"  HIGH  {w['clip_id']:<34} score {w['motion_score']:.4f}")
    print(f"\nshared HIGH order: {args.high_steps} steps over {len(high_train)} windows")
    print(f"shared LOW order:  {args.low_steps} steps over {len(low_train)} windows")
    print(f"\n{CFG / 'fixed_validation_samples.json'}")
    print(f"{CFG / 'shared_batch_order.json'}")


if __name__ == "__main__":
    main()

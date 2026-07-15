# GEN3C Flow-GRPO — Handoff / Context

_Last updated: 2026-07-10 (evening). This file is the single source of truth for continuing this work in a fresh session/agent._

## 0. PIVOT (2026-07-10): vanilla-VDM ablation now RUNNING; GEN3C runs terminated
The E1–E4 GEN3C continuations were terminated at ~iter 41–42 (user decision) and replaced by
**V1–V4**: identical experiments but initialized from the **base `Cosmos-Predict1-7B-Video2World`
checkpoint** (`checkpoints/Cosmos-Predict1-7B-Video2World-vanilla/model.pt`, gated HF repo — user
account has access) instead of the GEN3C reshoot weights. Question: can the vanilla video prior
learn the reshoot task via LoRA + recon/RL alone?
- Same GEN3C **architecture** (`MODEL_NAME_DICT` alias registered in `flowgrpo.py`); the two ckpts
  share 574/574 keys; the ONLY difference is `net.x_embedder.proj.1.weight` widened 72→328 for
  warp-conditioning channels (net input order `[x, input_mask, warp_pose]`).
- `flowgrpo.py --checkpoint_name` (default `Gen3C-Cosmos-7B` = old behavior). For the vanilla ckpt
  it seeds x_embedder cols[:72] from vanilla, zeros the warp cols, and makes that ONE matrix
  trainable (1.34M params) alongside LoRA — non_strict load would otherwise leave it at garbage
  init, and frozen zeros would make the warp permanently invisible.
- **ONE run, DDP across all 4 GPUs** (user decision; briefly launched as a 4-way V1–V4 ablation,
  then replaced): `runs/VD_vanilla_hps_geo_recon` — HPS+geo reward, `--recon_frac 0.5`, 300 iters,
  10k pool. Launcher: `run_fgrpo_4gpu.sh` (torchrun, 4 ranks; each rank samples its own clip per
  iter → 4 groups/iter; recon iters are rank-synced via `recon_rng` seed w/o RANK). Logs
  `runs/VD_vanilla_hps_geo_recon.out`, metrics `runs/VD_vanilla_hps_geo_recon/train.log`.
- **DDP hardening (learned the hard way)**: attempt 1 died at end-of-iter-0 — NCCL ALLREDUCE
  timeout, ranks 1–3 waited ~20min for rank 0 (wandb/video overhead) vs the 600s default →
  `flowgrpo.py` now inits the PG with `timeout=3h`. Attempt 2 tried `--ckpt_every 2` (new flag:
  gradient-checkpoint every Nth DiT block; 1=all [old behavior]) and OOM'd by 880MB at the iter-0
  update: an un-checkpointed block costs **~7GB** activations at 56k tokens, 14 unchecked ≈
  +100GB overshoots the 178GB card. Do NOT raise ckpt_every above 1 at 704x1280x121f.
  Attempt 3 died: scorer subprocesses inherited the torchrun env (RANK/MASTER_PORT/...) → HF code
  inside the scorer initialized a PG against the parent's rendezvous → poisoned NCCL store →
  watchdog hang → SIGABRT. Fix: `score_group` scrubs all dist vars from scorer envs (never seen
  in E-runs: the 1-GPU launcher sets no WORLD_SIZE).
  Attempt 4 died: NCCL **heartbeat monitor** (`TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC`, default 480s)
  SIGABRTs ranks that wait minutes in the end-of-iter allreduce — per-rank rollout+scoring skew
  is structural here. Fix: `run_fgrpo_4gpu.sh` exports `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=10800`
  to match the 3h PG timeout.
  Attempt 5 deadlocked (ALL previous NCCL symptoms were downstream of THIS): `use_wandb` is
  rank0-only, `want_video` derived from it, and the recon branch was gated on `not want_video` —
  so on video iters rank0 took the RL path while ranks1–3 took recon. Different branches issue
  different collective sequences → ops paired up wrong across ranks (the 225 param allreduces
  even "matched" across branches, silently mixing recon grads with RL grads, before the
  differing scalar-allreduce counts wedged all ranks in a permanent 100%-GPU NCCL spin).
  Invisible in E-runs: single GPU means is_main is always true. Fix: branch on rank-independent
  `video_iter`; only saving/uploading stays rank0-gated. **Rule: under DDP, any data-dependent
  branch that changes the collective sequence must be identical on every rank.**
  Attempt 6 = all five fixes; trained stably (25 iters overnight) but the MODEL collapsed:
  vanilla weights produce pure noise under the 10-step/eta0.3 rollout sampler at iter 0 (the
  sampler config was only ever validated on task-finetuned GEN3C weights), and GRPO then
  reward-hacked from noise into a universal "green grass" output by ~iter 14 (HPS group spread
  2.6 -> 0.3 = mode collapse). Recon math audited and CORRECT (GT = original clip; loss masks
  the pinned condition frame). Post-mortem grid: wandb VD_vanilla_hps_geo_recon.
- **Current (2026-07-11): two-stage vanilla plan** via `run_vanilla_2stage.sh` (auto-chains):
  1. `runs/VW_vanilla_warmup` — recon-ONLY (`--recon_frac 1.0`, now recons on video iters too),
     150 iters. flowgrpo.py uploads **recon GT / warp / x0-pred triplets** to wandb every
     `video_every` iters (`recon/{gt,warp,pred}`; recon_step return_pred, rank0-only, no
     collectives) so recon quality is inspectable.
  2. `runs/VD2_vanilla_rl` — the standard mix (HPS+geo, `--recon_frac 0.5`), 300 iters,
     `--resume_lora` from the warmup's last checkpoint. Launches only if stage 1 exits 0.
  Chain log: `runs/vanilla_2stage.out`. If stage-2 rollouts are still noise at iter 0, raise
  `--num_steps` (vanilla is not few-step robust) before burning GPU-days.
  Vanilla iter-0 baseline (deterministic across attempts): geo ≈ 0.20–0.41 (GEN3C: ~0.93) — the
  zero-init warp conditioning gives no camera adherence at start, as designed.
- Planned next speedup (not yet built): persistent reward scorers (HPS/VGGT currently reload
  from disk EVERY scoring call — see repeated "Loading checkpoint shards" in logs; keeping them
  resident saves ~60–150s/iter).
- E1–E4 artifacts are intact and resumable from `runs/<E>/lora_iter0039.pt` (see §6).
- **Clean-eval finding (why we look at this at all)**: SDE rollout videos are grainy by design
  (eta 0.3, 10 steps); a clean render (eta 0, 35 steps) removes the noise but stays soft AND
  washed-out (luma ~199 vs source ~132, contrast 33 vs 87, sat 15 vs 64) — global, not hole-local.
  Tools + side-by-sides in `clean_eval/` (`eval_clean.py`, `measure_quality.py`). Judge quality on
  clean renders, not training rollouts. Whether wash-out is under-training vs HPS reward drift is
  UNRESOLVED (base-model clean render would disambiguate).

## 1. Goal
Fine-tune the **GEN3C** starting model (cosmos-predict1, 7B DiT, image+camera→video "reshoot") with **online RL (Flow-GRPO)** so it produces better re-shot videos from a warped/holed conditioning input. Two reward axes, studied as an ablation:
- **HPSv3** — aesthetic/human-preference score of the generated video.
- **Geometric** — VGGT camera-adherence: does the generated video follow the target camera trajectory.

Plus an optional **supervised reconstruction (recon)** phase interleaved with RL: on ~50% of iterations, train on self-supervised inpainting data (a **round-trip warp** produces an original-camera video with holes; GT = the true original) with an EDM x0-MSE loss.

## 2. The 4 experiments (1 GPU each, GPUs 0–3)
| Run dir (`runs/<E>`) | Reward | Recon 50% | GPU |
|---|---|---|---|
| `E1_warp_hps` | HPS | no | 0 |
| `E2_warp_hps_geo` | HPS + geo | no | 1 |
| `E3_warp_hps_recon` | HPS | yes | 2 |
| `E4_warp_hps_geo_recon` | HPS + geo | yes | 3 |

wandb project: **`snu_csjihwanh/gen3c-flowgrpo`** (run names `E*_cont`).

## 3. Current state (as of this handoff)
- Initial **40-iter** runs (on a small 16-clip set) finished. Checkpoints `runs/<E>/lora_iter0039.pt` are the clean resume points; `train.log` truncated to iters 0–39.
- **Continuations are RUNNING**: resumed from iter39 → **iter 300**, now on the **FULL 10,000-clip OpenVid pool** with **on-the-fly VGGT geometry** (no precompute/storage). Launched via `run_fgrpo_1gpu.sh` with `--resume_lora … --start_iter 40 --iters 300 --clip_index openvid_index.json --video_every 5` (E3/E4 add `--recon_frac 0.5`).
- ETA to iter 300: E1/E2 ~4–4.5 days, E3/E4 ~2 days.
- Logs: `runs/<E>_cont.out` (stdout), `runs/<E>/train.log` (jsonl per-iter metrics).

## 4. Key files
- **`flowgrpo.py`** — the whole trainer (~760 lines). Flow-GRPO SDE sampler + PPO-clipped LoRA update + recon step + on-the-fly conditioning.
  - `get_vggt()` / `clip_geometry(clip_id,…)` — lazy VGGT-Omega; returns per-frame depth/pose/intrinsics for ANY clip (precompute in `--vggt_root` if present, else compute from the source mp4 in `/NHNHOME/datasets/openvid/videos/<clip>`).
  - `build_4d_conditioning(item,…)` — Cache4D per-frame 4D warp along a synthetic camera trajectory; returns `(warp_img, warp_msk, w2c, K, ref_tensor)`. `ref_tensor` is `(1,3,1,H,W)` in [-1,1] (NOT a path — the pipeline accepts a tensor).
  - `make_recon_batch(clip_id,…)` — on-the-fly round-trip warp → `(orig_pix[-1,1], cond_state[0,1], cond_mask)` for recon.
  - `recon_step(…)` — supervised EDM x0-MSE loss; casts all float condition tensors + net inputs to bf16 (`dt`) to avoid dtype mismatch.
  - Sampling: if `--clip_index` set, sample the full pool (`clip_pool`); else use `--inputs` (16-clip inputs.json). Recon uses on-the-fly `make_recon_batch` when `clip_pool` is set, else precomputed `load_recon_batch`.
- **`run_fgrpo_1gpu.sh`** — single-GPU launcher. `run_fgrpo_1gpu.sh <out_dir> <gpu> <with_geo> <inputs.json> [extra…]`. Hardcodes base config (`--group_size 6 --num_steps 10 --grad_steps 4 --eta 0.3 --guidance 7.0 --height 704 --width 1280 --num_frames 121 --score_frames 8 --lr 1e-4 --clip 0.2 --lora_rank 8 --video_every 5`); `"$@"` overrides win (argparse takes the last).
- **`continue_all.sh`** — orchestrator that WAITS for each run's `history.json` then resumes to iter 300. **Superseded** — the initial runs already finished, so continuations were launched directly (see §6). Keep for reference only.
- `score_hps.py` — HPSv3 scorer subprocess (its own venv, transformers 4.45.2; **batch ≤4** or OOM). `reward(image_paths, prompts)`.
- `score_geo.py` — VGGT camera-adherence subprocess (Umeyama-aligned centers + rel-rotation; geo = 0.7·trans + 0.3·rot).
- `roundtrip_dataset.py` / `roundtrip_warp.py` — precompute round-trip recon data (used for the 16-clip runs; the 10k continuation does it on-the-fly instead).
- `openvid_index.json` — 10k clips: `{clip_id: {caption, …}}`. `runs/inputs.json` — the 16-clip spec (id/prompt/trajectory/…). `runs/vggt4d/<clip>/` — precomputed geometry for the 16 (geom.npz + frames/).

## 5. Design decisions & bug history (do NOT re-introduce)
- **Per-frame 4D conditioning** (Cache4D), NOT single-frame Cache3D — single-frame froze the scene (user-caught). Target frame t warps from source frame t.
- **Warp video save**: use `wv.clamp(0,1)` directly. Do NOT remap `(wv+1)/2` — holes are at -1 and that remap whitened valid [0,1] pixels (the "whity warp" bug).
- **Motion 0.12** (not 0.25): cleaner warps, ~15% holes.
- **Round-trip detour dist 0.05–0.10** (not 0.3): 0.3 pushed subjects out of frame.
- **HPS batch ≤4**; reward subprocesses co-locate on the policy GPU with `empty_cache()` before scoring.
- **Update-pass OOM fix**: block gradient checkpointing on `model.net.blocks` + no_grad uncond CFG branch + empty_cache per grad term.
- **On-the-fly storage**: storing 10k geometries is infeasible (~600 GB, blows quota) → compute VGGT per iteration from the mp4 (~8 s, negligible), write transient temp frames under `--out_dir`, delete immediately.
- **`dict.get` eager-default bug (FIXED)**: `item.get("id", item["image_path"])` evaluates `item["image_path"]` eagerly → KeyError for 10k items (no `image_path` key). Now `item.get("id") or item.get("image_path","")`. This crashed the first 10k launch at end-of-iter-40 logging.
- **video_every fix**: recon never lands on a `video_every` boundary, so a real reshoot video uploads every 5 steps (was "random" because recon iters skipped the video).
- **`pgrep -f flowgrpo.py` self-matches** diagnostic shell commands (they contain the string). Count python procs by pid/GPU, not this pattern.

## 6. How to operate
**Check status**
```
cd .../experiments/gen3c_rl/runs
for E in E1_warp_hps E2_warp_hps_geo E3_warp_hps_recon E4_warp_hps_geo_recon; do
  tail -1 $E/train.log; done            # last per-iter metrics
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
grep -iE "Traceback|Error:" runs/*_cont.out
```
**Relaunch one continuation** (GPUs must be free for that index)
```
RL=.../experiments/gen3c_rl; RUNS=$RL/runs
nohup bash $RL/run_fgrpo_1gpu.sh $RUNS/<E> <GPU> <GEO 0|1> $RUNS/inputs.json \
  --resume_lora $RUNS/<E>/lora_iter<NNNN>.pt --start_iter <N+1> --iters 300 \
  --clip_index $RL/openvid_index.json --video_every 5 --run_name <E>_cont [--recon_frac 0.5] \
  > $RUNS/<E>_cont.out 2>&1 &
```
Resume from the latest `lora_iter*.pt`; set `--start_iter` to that iter+1. E3/E4 need `--recon_frac 0.5`; E2/E4 pass `<GEO>=1`.

## 7. Pending / next
- Let continuations reach iter 300 (or "much more" — user wants stronger output; extend `--iters` and resume if needed).
- **Final 4-way comparison** (geo × recon): generate reshoots on a held-out set from each final LoRA, score HPS+geo, compare qualitatively (original + warp/holed + reshoot videos).
- Watch for: OOM (VGGT 16 GB resident + 7B), bad/corrupt OpenVid clips (wrap `clip_geometry` failures to skip), disk (transient temp frames only).

# Cosmos3 Video SFT — Usable Training Datasets

Inventory of the colonoscopy corpus at `/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/colonoscopy`,
scored for **Cosmos3 Vision Generator SFT** (`cookbooks/cosmos3/generator/audiovisual/finetune/`).
SFT trains on **video clips + structured `caption_json`** (JSONL). So a dataset is usable only if
it provides real **video files** (or assemblable frame sequences) — still-image sets are excluded.

## ✅ Primary training set — real video files

| Dataset | # video files | Container / codec | Res | FPS | Typical len | Caption source | License | Notes |
|---|---|---|---|---|---|---|---|---|
| **hyper-kvasir-videos** | 747 | `.avi` (vc1/mixed) | 720×576 | 25 | ~120 s | finding labels (labeled split) + generic (unlabeled) | CC BY 4.0 | Largest source; GI endoscopy incl. colon. Needs clipping. |
| **vim-polyp** | 137 | `.avi` (mpeg4) | 720×576 | 25 | ~15 s | **rich filename** (segment, polyp type, histology) | CC BY 4.0 | Already short; best metadata for captions. |
| **colonoscopic-mesejo** | 152 (76 WL + 76 NBI) | `.mp4` (mpeg4) | 768×576 | 25 | ~15 s | lesion class (adenoma/hyperplasic/serrated) + WL/NBI | research, cite | Already short; clean light-mode label. |
| **ldpolypvideo** | 103 | `.avi` (h264) | 768×576 | ~25 | ~280 s | polyp present/absent (folder) + per-frame boxes | cite MICCAI'21 | Long; clip it. Polyp/no-polyp condition. |
| **cas-colon** | 78 | `.mp4` (h264) | 840×720 | 60 | ~530 s | **10 anatomical-segment** labels (Label/*.csv) | **CC BY-NC-ND 4.0** ⚠️ | Long; richest anatomy labels. See license caveat. |

**Total: ~1,217 source videos.** Long ones (cas-colon, ldpolypvideo, hyper-kvasir) get split into
fixed-length training clips; mesejo and vim-polyp are already clip-length.

## ⚠️ Secondary — frames only (assemblable into clips later, extra work)

| Dataset | Content | Why deferred |
|---|---|---|
| **real-colon** | 123 seqs of extracted frames + bbox annotations | Highest-value real colonoscopy, but stored as frames; must be re-encoded into mp4 clips per sequence. Strong phase-2 add. |
| **nerthus** | 21 bowel-prep videos → frames | Frames only; small; bowel-prep-score condition. |
| **kumc (PolypsSet)** | frames from 80 sequences | Discontinuous frames, not clean video. |

## ❌ Excluded — still images (not video SFT)
`image_datasets/*` (hyper-kvasir-images, kvasir-seg, kvasir-sessile, cvc-polyp-bundles,
vim-polyp-histology) and `geometry_datasets/c3vd`. Could feed image-conditioning / a separate
image model, but not this video-SFT run.

## Caption strategy (the real gap — no native text captions exist)
SFT needs a `caption_json` per clip. Plan:
- **Phase 1 (fast, template):** synthesize `caption_json` from each dataset's existing labels —
  e.g. vim-polyp filename fields, cas-colon segment CSV, mesejo lesion class + WL/NBI,
  ldpolypvideo polyp presence. Gets a real SFT run going today.
- **Phase 2 (quality):** auto-caption clips with a VLM (or the Cosmos3 Reasoner) for dense
  `temporal_caption`, merged with the structured label fields.

## License caveat
**cas-colon is CC BY-NC-ND 4.0** (No-Derivatives). Training a generative model on it is plausibly
a derivative work — fine for internal research, but **exclude it if the finetuned model will be
released**. All others are CC BY 4.0 / research-cite and safe to train on.

## Starter recommendation
Validate the pipeline with a **balanced subset** from the CC BY 4.0 + short sources
(vim-polyp + mesejo + a clipped slice of hyper-kvasir), template captions, then scale up and add
real-colon in phase 2.

#!/usr/bin/env python
"""Stream-download all dynpose-100k shards of kairunwen/DynamicVerse:
download one shard -> unzip -> delete the zip (to fit in available disk).
Resumable: skips shards whose .done marker exists. Logs progress + free space.
"""
import os, sys, shutil, subprocess, time, json
from huggingface_hub import hf_hub_download

REPO = "kairunwen/DynamicVerse"
BASE = "/NHNHOME/WORKSPACE/26moe001_D/csjihwanh/dcvid/DynamicVerse/dynpose-100k"
EXTRACT = os.path.join(BASE, "extracted")
ZIPDIR = os.path.join(BASE, "_zips")
MARK = os.path.join(BASE, "_done")
for d in (EXTRACT, ZIPDIR, MARK):
    os.makedirs(d, exist_ok=True)

shards = [f"dynpose-100k/dynpose-{i:04d}.zip" for i in range(90)]

def freeTB(p=BASE):
    return shutil.disk_usage(p).free / 1e12

def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

log(f"START {len(shards)} shards | free={freeTB():.2f}TB")
for idx, rfile in enumerate(shards):
    name = os.path.basename(rfile)[:-4]          # dynpose-0000
    done = os.path.join(MARK, name + ".done")
    if os.path.exists(done):
        log(f"[{idx+1}/90] skip {name} (done)")
        continue
    if freeTB() < 0.15:                          # safety stop under 150GB free
        log(f"ABORT: low disk ({freeTB():.2f}TB free) before {name}")
        sys.exit(3)
    t0 = time.time()
    # download (resumable) directly into ZIPDIR
    for attempt in range(3):
        try:
            zp = hf_hub_download(REPO, rfile, repo_type="dataset", local_dir=ZIPDIR)
            break
        except Exception as e:
            log(f"  download retry {attempt+1} for {name}: {repr(e)[:120]}")
            time.sleep(10)
    else:
        log(f"  FAILED download {name}, skipping")
        continue
    sz = os.path.getsize(zp) / 1e9
    log(f"[{idx+1}/90] downloaded {name} ({sz:.1f}GB) in {time.time()-t0:.0f}s -> unzip")
    # unzip
    r = subprocess.run(["unzip", "-q", "-o", zp, "-d", EXTRACT])
    if r.returncode != 0:
        log(f"  UNZIP FAILED {name} (rc={r.returncode}); keeping zip for inspection")
        continue
    os.remove(zp)
    open(done, "w").close()
    log(f"[{idx+1}/90] DONE {name} | free={freeTB():.2f}TB")

# clean cache dir inside ZIPDIR
shutil.rmtree(os.path.join(ZIPDIR, ".cache"), ignore_errors=True)
log("ALL DYNPOSE SHARDS DONE")

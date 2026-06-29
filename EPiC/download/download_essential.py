from huggingface_hub import snapshot_download

# Essential models for I2V camera-control eval (Qwen captioner skipped; captions provided manually).
jobs = [
    ("THUDM/CogVideoX-5b-I2V", "../pretrained/CogVideoX-5b-I2V"),
    ("tencent/DepthCrafter", "../pretrained/DepthCrafter"),
    ("stabilityai/stable-video-diffusion-img2vid", "../pretrained/stable-video-diffusion-img2vid"),
]
for repo_id, local_dir in jobs:
    print(f"==> downloading {repo_id} -> {local_dir}", flush=True)
    snapshot_download(repo_id=repo_id, local_dir=local_dir, local_dir_use_symlinks=False)
    print(f"==> DONE {repo_id}", flush=True)
print("ALL ESSENTIAL DOWNLOADS DONE", flush=True)

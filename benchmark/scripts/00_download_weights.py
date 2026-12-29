from huggingface_hub import snapshot_download
for r in ["MahmoodLab/UNI2-h", "MahmoodLab/conch"]:
    p = snapshot_download(r)
    print("DONE", r, p, flush=True)

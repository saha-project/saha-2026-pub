"""B0. Per-core H&E crops for B1 (saha env: openslide + pyarrow; cellpose3 env has neither).
For each depth-tier TMA core: level-0 SVS region spanning its benchmark cells (+30 um), 2x mean-pooled (0.495 um/px), uint8.
Output: N_optional/out/crops/{slide}__{core}.npz (rgb, x0, y0) and cells.csv.gz (rna_cell, slide, core_id, svs_x_ref, svs_y_ref).
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import glob, os, numpy as np, pandas as pd, openslide
B = f"{SAHA_DATA_DIR}/analysis/I_depth_benchmark"
HE = f"{SAHA_DATA_DIR}/release_v2/he"
O = f"{SAHA_DATA_DIR}/analysis/N_optional/out"; os.makedirs(f"{O}/crops", exist_ok=True)
DS = 2; PAD = int(30 / 0.2476)
idx = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{B}/out/he_embed/he_index_shard*of08.csv.gz"))], ignore_index=True)
idx = idx.join(pd.read_parquet(f"{B}/out/cells.parquet", columns=["core_id"]), on="rna_cell")
idx[["rna_cell", "slide", "core_id", "svs_x_ref", "svs_y_ref"]].to_csv(f"{O}/cells.csv.gz", index=False)
for s in ["A2", "A3"]:
    o = openslide.OpenSlide(f"{HE}/PROS_{s}_same_slide_H&E.svs"); W0, H0 = o.dimensions
    for core, g in idx[idx.slide == s].groupby("core_id"):
        x0 = max(int(g.svs_x_ref.min()) - PAD, 0); y0 = max(int(g.svs_y_ref.min()) - PAD, 0)
        x1 = min(int(g.svs_x_ref.max()) + PAD, W0); y1 = min(int(g.svs_y_ref.max()) + PAD, H0)
        w = (x1 - x0) // DS * DS; h = (y1 - y0) // DS * DS
        rgb = np.asarray(o.read_region((x0, y0), 0, (w, h)).convert("RGB"), dtype=np.float32)
        rgb = rgb.reshape(h // DS, DS, w // DS, DS, 3).mean((1, 3)).round().astype(np.uint8)
        np.savez(f"{O}/crops/{s}__{core}.npz", rgb=rgb, x0=x0, y0=y0)
        print(s, core, len(g), rgb.shape, flush=True)
print("ok")

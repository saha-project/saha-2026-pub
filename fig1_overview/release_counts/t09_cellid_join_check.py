"""Task 9 check: revision/generate_Fig4_metrics.py joins CosMx RNA and protein cells on
(sample_key, 'cell' id) and treats them as 'the same physical cells'. RNA and protein were run on
serial sections (Cell draft), so a shared cell id should NOT mean a shared location.
Test: for id-matched pairs, compare global centroids (px) in RNA vs protein objects.
Reads obs only via h5py (no X)."""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import h5py, numpy as np, pandas as pd
B = f"{SAHA_DATA_DIR}/2025_SAHA/Data/preprocessed/h5ad/"
def col(o, k):
    d = o[k]
    if isinstance(d, h5py.Group):  # categorical
        cats = d["categories"][:].astype(str); return cats[d["codes"][:]]
    v = d[:]; return v.astype(str) if v.dtype.kind in "SO" else v
def obs(f):
    o = h5py.File(B + f, "r")["obs"]
    return pd.DataFrame({k: col(o, k) for k in ["cell", "SAHA_name", "CenterX_global_px", "CenterY_global_px"]})
p, r = obs("PRT/SAHA_All_PRT_share2.h5ad"), obs("RNA/SAHA_All_RNA_share.h5ad")
for d, pre in [(p, "SAHA_CP_"), (r, "SAHA_CR_")]:
    d["key"] = d.SAHA_name.str.replace(pre, "", regex=False).str.replace("_R1", "").str.replace("_R2", "")
m = p.merge(r, on=["key", "cell"], suffixes=("_p", "_r"))
m["dist_px"] = np.hypot(m.CenterX_global_px_p - m.CenterX_global_px_r, m.CenterY_global_px_p - m.CenterY_global_px_r)
print("id-matched pairs:", len(m))
print(m.groupby("key").dist_px.describe(percentiles=[.5]).round(1).to_string())
print("overall median px:", m.dist_px.median(), "| frac within 20 px (~2.4 um):", (m.dist_px < 20).mean().round(4))

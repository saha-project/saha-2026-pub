"""Task 4: median transcripts/genes per cell per organ x panel, from obs columns only (h5py/zarr; X never loaded).
CosMx: nCount_RNA / nFeature_RNA (AtoMx; target probes only). Xenium: transcript_counts / n_genes.
Writes t04_median_counts.csv."""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import h5py, zarr, numpy as np, pandas as pd, os
B = f"{SAHA_DATA_DIR}/"
OUT = os.path.dirname(os.path.abspath(__file__))
def col(o, c):
    g = o[c]
    if isinstance(g, (h5py.Group, zarr.Group)):
        cats = np.array([x.decode() if isinstance(x, bytes) else x for x in g["categories"][:]], dtype=object)
        codes = g["codes"][:]; return np.where(codes >= 0, cats[np.clip(codes, 0, None)], None)
    return g[:]
rows = []
def add(obj, organ, panel, group, n, f, fov_pass=None):
    for sub, m in [("all", np.ones(len(n), bool))] + ([("FOV_pass", fov_pass)] if fov_pass is not None else []):
        rows.append(dict(object=obj, organ=organ, panel=panel, group=group, subset=sub, n_cells=int(m.sum()),
                         median_transcripts=float(np.median(n[m])), median_genes=float(np.median(f[m]))))
# CosMx UCC 1K, v1 preprint per-organ objects
P = B + "2025_SAHA/Data/preprocessed/h5ad/RNA/"
for org, fn in [("appendix","SAHA_APE_RNA"),("bone_marrow","SAHA_BM_RNA"),("colon","SAHA_COL_RNA"),("ileum","SAHA_ILE_RNA"),
                ("liver","SAHA_LIV_RNA_A1"),("liver","SAHA_LIV_RNA_A2"),("lymph_node","SAHA_LN_RNA"),("pancreas","SAHA_PANC_RNA"),
                ("prostate","SAHA_PROS_RNA"),("stomach","SAHA_STO_RNA")]:
    with h5py.File(P + fn + ".h5ad", "r") as h:
        o = h["obs"]; n = col(o, "nCount_RNA").astype(float); f = col(o, "nFeature_RNA").astype(float)
        panel = col(o, "Panel"); fp = (col(o, "qcFlagsFOV") == "Pass") if "qcFlagsFOV" in o else None
        for p in pd.unique(panel):
            m = panel == p; tag = "TAP 1000plx (pre-commercial)" if p == "1000plx" else "UCC 1K"
            add(fn, org, tag, "object", n[m], f[m], None if fp is None else fp[m])
# CosMx 6K Discovery, ileum IBD_A1/A2 (EC04)
with h5py.File(B + "2025_SAHA/Analysis/IBD_integration/SAHA_IBD_RNA.h5ad", "r") as h:
    o = h["obs"]; add("SAHA_IBD_RNA", "ileum", "6K Discovery", "object", col(o, "nCount_RNA").astype(float), col(o, "nFeature_RNA").astype(float),
                      (col(o, "qcFlagsFOV") == "Pass") if "qcFlagsFOV" in o else None)
# CosMx 19K, PROS v2 objects
for s in ["A2", "A3"]:
    o = zarr.open(B + f"release_v2/export/SAHA_CosMx_PROS_{s}.zarr/tables/rna/obs", mode="r")
    add(f"SAHA_CosMx_PROS_{s} (v2)", "prostate", "19K", "object", col(o, "nCount_RNA").astype(float), col(o, "nFeature_RNA").astype(float))
# Xenium Multi-tissue 377, per-sample objects grouped by organ x run
X = B + "2025_SAHA/Data/preprocessed/h5ad_sample/RNA/"
acc = {}
for fn in sorted(os.listdir(X)):
    if not fn.endswith(".h5ad"): continue
    _, _, org, _, run = fn.split("_")[:5]
    with h5py.File(X + fn, "r") as h:
        o = h["obs"]; acc.setdefault((org, run), []).append((col(o, "transcript_counts").astype(float), col(o, "n_genes").astype(float)))
omap = {"APE": "appendix", "ILE": "ileum", "PANC": "pancreas"}
for (org, run), L in acc.items():
    add(f"SAHA_XR_{org}_*_{run}_* ({len(L)} files)", omap[org], "Xenium MT 377", run, np.concatenate([a for a, _ in L]), np.concatenate([b for _, b in L]))
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/t04_median_counts.csv", index=False)
print(df.to_string(index=False))

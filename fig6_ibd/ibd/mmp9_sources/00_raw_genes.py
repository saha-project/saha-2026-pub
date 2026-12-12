"""Raw counts for MMP9, granulocyte / myeloid markers and IFN-gamma response genes, row-aligned to B_ibd/cache.

Sources (read-only), same ones and same row order as scripts/01_build_cache.py:
  C2 CosMx 6K / Xenium 5K : IBD_Exploration cosmx_c1_spatial / xenium_c1_spatial, layer 'counts' (2,551 shared genes)
  C2 CosMx 1K             : Dulai 1K mtx per sample (raw)
  cohort 1 CosMx 6K       : IBD_integration/SAHA_IBD_RNA.h5ad layer 'raw' (full 6K panel; coordinate-aligned to cache)
  healthy ref CosMx 1K    : SAHA_ILE_RNA.h5ad layer 'raw'
Genes not on a panel are NaN. Check: MMP9 raw > 0 must equal cache MMP9 (log-normalised) > 0 for every dataset.
Output: raw_genes.parquet
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import os, glob
import numpy as np, pandas as pd, anndata as ad, scipy.io, scipy.sparse as sp

ROOT = f"{SAHA_DATA_DIR}/2025_SAHA"
EXP = f"{ROOT}/Analysis/IBD_Exploration/outputs"
B = f"{ROOT}/Analysis/Cell_Resource_2026/B_ibd"
HERE = os.path.dirname(os.path.abspath(__file__))
G = ("MMP9 S100A8 S100A9 S100A12 CXCR1 CXCR2 CSF3R FCGR3B CEACAM8 MPO ELANE "
     "CD14 FCN1 LYZ C1QA CD68 STAT1 CXCL9 CXCL10 GBP1 IDO1 CD19 MS4A1").split()


def pick(X, var, n_chunk=50_000):
    var = pd.Index(var); have = [g for g in G if g in var]; idx = var.get_indexer(have)
    blocks = []
    for i in range(0, X.shape[0], n_chunk):
        b = X[i:i + n_chunk]
        b = sp.csr_matrix(b)[:, idx] if not isinstance(b, np.ndarray) else b[:, idx]
        blocks.append(b.toarray() if sp.issparse(b) else np.asarray(b))
    M = np.vstack(blocks).astype(np.float32)
    return pd.DataFrame({g: (M[:, have.index(g)] if g in have else np.nan) for g in G})


out = []
for ds, f in [("C2_CosMx6K", "cosmx_c1_spatial"), ("C2_Xenium5K", "xenium_c1_spatial")]:
    a = ad.read_h5ad(f"{EXP}/{f}.h5ad", backed="r")
    out.append((ds, pick(a.layers["counts"], a.var_names))); a.file.close()

nc = pd.read_csv(f"{ROOT}/Analysis/IBD_integration/Dulai_IBD_data/NC_compare_11122025_meta.csv", encoding="utf-8-sig")
parts = []
for sid in sorted(nc[nc.panel == "CosMx 1K"].sample_id):
    d = f"{B}/cache/dulai/CosMx_1k_16/{sid}"
    parts.append(pick(scipy.io.mmread(f"{d}_counts.mtx").T.tocsr(), open(f"{d}_genes.txt").read().splitlines()))
out.append(("C2_CosMx1K", pd.concat(parts, ignore_index=True)))

a = ad.read_h5ad(f"{ROOT}/Analysis/IBD_integration/SAHA_IBD_RNA.h5ad", backed="r")
out.append(("C1_CosMx6K", pick(a.layers["raw"], a.var_names))); a.file.close()
a = ad.read_h5ad(f"{ROOT}/Data/preprocessed/h5ad/RNA/SAHA_ILE_RNA.h5ad", backed="r")
out.append(("SAHA_H_CosMx1K", pick(a.layers["raw"], a.var_names))); a.file.close()

frames = []
for ds, df in out:
    c = pd.read_parquet(f"{B}/cache/{ds}.parquet", columns=["cell", "section", "MMP9"])
    assert len(c) == len(df), ds
    agree = ((df.MMP9.to_numpy() > 0) == (c.MMP9.to_numpy() > 0)).mean()
    print(ds, len(df), "MMP9>0 agreement with cache:", agree, "| on panel:", [g for g in G if df[g].notna().all()], flush=True)
    assert agree == 1.0, ds
    frames.append(pd.concat([c[["cell", "section"]].assign(dataset=ds), df.add_prefix("raw_")], axis=1))
pd.concat(frames, ignore_index=True).to_parquet(f"{HERE}/raw_genes.parquet", index=False)

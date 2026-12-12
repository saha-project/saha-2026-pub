"""Build a uniform per-dataset cell cache for the B_ibd re-analyses.

Each dataset -> cache/<name>.parquet with columns
  cell, dataset, cohort, platform, panel, section, patient, block, tissue,
  disease, state, x_um, y_um, ct_major, ct_minor, in_nature_subsample,
  + one float32 column per needed gene (log1p(normalize_total 1e4)).

Normalisation matches the preprint pipeline: the IBD_Exploration spatial h5ads
already hold log1p(1e4) on the 2,551 shared 6K/5K genes in .X, used as is.
Datasets that start from raw counts (Dulai CosMx 1K, SAHA healthy ileum 1K)
get normalize_total(1e4) over their own panel then log1p.

Sources are read-only.
"""
from __future__ import annotations
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import os, glob
import numpy as np
import pandas as pd
import anndata as ad
import scipy.io
import scipy.sparse as sp

ROOT = f"{SAHA_DATA_DIR}/2025_SAHA"
EXP = f"{ROOT}/Analysis/IBD_Exploration/outputs"
B = f"{ROOT}/Analysis/Cell_Resource_2026/B_ibd"
CACHE = f"{B}/cache"
CPX = 0.1203  # CosMx um / px (verified against IBD_Exploration spatial obsm)

GENES = sorted(set("""
MMP9 BMP2 BMP4 GREM1 RSPO3
STAT1 STAT2 GBP1 GBP5 CXCL9 CXCL10 CXCL11 IRF1 IRF7 IRF8 OAS1 MX1 TAP1 TAP2 IDO1 IFNG
CD3E CD4 CD8A CD68 CD163 CD19
CD68 CD163 ITGAX ITGAM TREM2 FCGR3A
PDGFRA PDGFRB ENG WNT5A SFRP1
TNF IL1B IL6 IL10 CXCL2 IL18
ACTA2 DES MYH11 RGS5 F3 CD81 C3 CHI3L1 IL11 MMP3 COL1A1 DCN PI16 SOX6 NRG1 ADAMDEC1 C7 NOTCH3 MCAM FAP POSTN PDPN THY1 EPCAM PTPRC
""".split()))

META = ["cell", "dataset", "cohort", "platform", "panel", "section", "patient",
        "block", "tissue", "disease", "state", "x_um", "y_um", "ct_major",
        "ct_minor", "in_nature_subsample"]


def gene_frame(X, var_names):
    var_names = pd.Index(var_names)
    have = [g for g in GENES if g in var_names]
    idx = var_names.get_indexer(have)
    out = {}
    for start in range(0, X.shape[0], 50_000):
        blk = X[start:start + 50_000]
        blk = blk[:, idx]
        blk = blk.toarray() if sp.issparse(blk) else np.asarray(blk)
        for k, g in enumerate(have):
            out.setdefault(g, []).append(blk[:, k].astype(np.float32))
    return pd.DataFrame({g: np.concatenate(v) for g, v in out.items()})


def lognorm(C):
    C = sp.csr_matrix(C, dtype=np.float32)
    tot = np.asarray(C.sum(1)).ravel()
    tot[tot == 0] = 1
    C = sp.diags(1e4 / tot) @ C
    C.data = np.log1p(C.data)
    return C.tocsr()


def save(meta, genes, name):
    df = pd.concat([meta.reset_index(drop=True)[META], genes.reset_index(drop=True)], axis=1)
    df.to_parquet(f"{CACHE}/{name}.parquet", index=False)
    print(f"[cache] {name}: {len(df):,} cells, {df.section.nunique()} sections, "
          f"genes={genes.shape[1]}; missing={[g for g in GENES if g not in genes.columns]}")


nature_ids = set(ad.read_h5ad(f"{ROOT}/Analysis/IBD_cohort_comp/outputs/adata_c1heavy_meta.h5ad",
                              backed="r").obs_names)

# ---------- C2 CosMx 6K + Xenium 5K (4 Dulai patients; preprint inputs) ----------
for fname, plat, panel in [("cosmx_c1_spatial", "CosMx", "CosMx6K"),
                           ("xenium_c1_spatial", "Xenium", "Xenium5K")]:
    a = ad.read_h5ad(f"{EXP}/{fname}.h5ad", backed="r")
    o = a.obs
    rds_dir = "CosMx_6k_4" if plat == "CosMx" else "Xenium_5K_4"
    minor = {}
    for f in glob.glob(f"{CACHE}/dulai/{rds_dir}/*_meta.csv"):
        sid = os.path.basename(f).split("_")[0]
        m = pd.read_csv(f, usecols=["cell", "ct_minor"])
        pref = ("cosmx_c1_" if plat == "CosMx" else "xenium_c1_") + sid + "_"
        minor.update(dict(zip(pref + m.cell.astype(str), m.ct_minor)))
    s = np.asarray(a.obsm["spatial"])
    meta = pd.DataFrame({
        "cell": o.index, "dataset": f"C2_{panel}", "cohort": "C2", "platform": plat,
        "panel": panel, "section": o["sample"].astype(str).values,
        "block": o["block"].astype(str).str.split().str[0].values,
        "tissue": o["tissue_type"].astype(str).values, "disease": o["disease"].astype(str).values,
        "state": o["disease_state"].astype(str).values, "x_um": s[:, 0], "y_um": s[:, 1],
        "ct_major": o["ct_major"].astype(str).values,
        "ct_minor": pd.Series(o.index).map(minor).values,
        "in_nature_subsample": o.index.isin(nature_ids)})
    meta["patient"] = meta["block"]
    print(f"  {panel}: ct_minor mapped for {meta.ct_minor.notna().mean():.1%} cells")
    save(meta, gene_frame(a.X, a.var_names), f"C2_{panel}")
    a.file.close()

# ---------- C2 CosMx 1K (16 blocks, 11 patients; not used in preprint) ----------
nc = pd.read_csv(f"{ROOT}/Analysis/IBD_integration/Dulai_IBD_data/NC_compare_11122025_meta.csv",
                 encoding="utf-8-sig")
nc = nc[nc.panel == "CosMx 1K"].set_index("sample_id")
metas, gfs = [], []
for sid in sorted(nc.index):
    d = f"{CACHE}/dulai/CosMx_1k_16/{sid}"
    C = scipy.io.mmread(f"{d}_counts.mtx").T.tocsr()          # cells x genes
    # splitlines, not split: the CosMx 1K panel has a gene named "MHC I" (bug fixed 2026-11-15, see B_ibd/BUGFIX_2026-11-15.md)
    genes = open(f"{d}_genes.txt").read().splitlines()
    cells = open(f"{d}_cells.txt").read().splitlines()
    assert C.shape == (len(cells), len(genes)), (sid, C.shape, len(cells), len(genes))
    m = pd.read_csv(f"{d}_meta.csv").set_index("cell").loc[cells]
    r = nc.loc[sid]
    meta = pd.DataFrame({
        "cell": [f"c2_1k_{sid}_{c}" for c in cells], "dataset": "C2_CosMx1K", "cohort": "C2",
        "platform": "CosMx", "panel": "CosMx1K", "section": f"c2_1k_{sid}",
        "patient": r.block.split()[0], "block": r.block.replace(" ", "_"), "tissue": r.tissue_type,
        "disease": r.disease, "state": r.disease_state,
        "x_um": m.x_raw.values * CPX, "y_um": m.y_raw.values * CPX,
        "ct_major": m.ct_major.astype(str).values, "ct_minor": m.ct_minor.astype(str).values,
        "in_nature_subsample": False})
    metas.append(meta); gfs.append(gene_frame(lognorm(C), genes))
save(pd.concat(metas), pd.concat(gfs), "C2_CosMx1K")

# ---------- C1 SAHA IBD ileum CosMx 6K (8 cores) ----------
lab = pd.read_csv(f"{ROOT}/Analysis/IBD_Exploration/data/responder_labels.csv").set_index("section_id")
a = ad.read_h5ad(f"{EXP}/cosmx_c2_spatial.h5ad", backed="r")
o = a.obs
_fo = ad.read_h5ad(f"{ROOT}/Analysis/IBD_integration/SAHA_IBD_RNA.h5ad", backed="r").obs
# same 437,749 cells; verify row order by coordinates before borrowing fine labels
same = (len(_fo) == len(o)) and np.allclose(_fo["CenterX_global_px"].values, o["CenterX_global_px"].values)
print(f"  C1 fine-label row alignment by coordinates: {same}")
fine = _fo["cell_type_general"] if same else pd.Series([None] * len(o))
s = np.asarray(a.obsm["spatial"])
sec = o["SAHA_Sample"].astype(str).values
pat = [lab.loc[x, "matched_patient"] if isinstance(lab.loc[x, "matched_patient"], str) else x for x in sec]
meta = pd.DataFrame({
    "cell": o.index, "dataset": "C1_CosMx6K", "cohort": "C1", "platform": "CosMx", "panel": "CosMx6K",
    "section": sec, "patient": pat, "block": sec, "tissue": "Ileum", "disease": "CD",
    "state": "IBD", "x_um": s[:, 0], "y_um": s[:, 1], "ct_major": o["ct_major"].astype(str).values,
    "ct_minor": fine.values.astype(str) if len(fine) == len(o) else None,
    "in_nature_subsample": o.index.isin(nature_ids)})
print(f"  C1 nature subsample: {meta.in_nature_subsample.sum():,} / {len(meta):,}")
save(meta, gene_frame(a.X, a.var_names), "C1_CosMx6K")
a.file.close()

# ---------- SAHA healthy ileum CosMx 1K (4 donors x 3 runs) ----------
a = ad.read_h5ad(f"{ROOT}/Data/preprocessed/h5ad/RNA/SAHA_ILE_RNA.h5ad", backed="r")
o = a.obs
SN2MAJOR = {"T.NK": "T/NK", "Fibroblast": "Mesenchymal", "Smooth muscle": "Mesenchymal",
            "Epithelial": "Epithelial", "Macrophage": "Myeloid", "DC": "Myeloid", "B cell": "B",
            "Plasma cell": "Plasma", "Endothelial": "Endothelial", "Neural": "Neuron"}
meta = pd.DataFrame({
    "cell": o.index, "dataset": "SAHA_H_CosMx1K", "cohort": "SAHA_H", "platform": "CosMx",
    "panel": "CosMx1K", "section": o["section_ID"].astype(str).values,
    "patient": o["SAHA_Sample"].astype(str).values, "block": o["SAHA_Sample"].astype(str).values,
    "tissue": "Ileum", "disease": "Healthy", "state": "Healthy",
    "x_um": o["CenterX_global_px"].values * CPX, "y_um": o["CenterY_global_px"].values * CPX,
    "ct_major": o["Insitutype_snRNA"].astype(str).map(SN2MAJOR).fillna("Unknown").values,
    "ct_minor": o["Insitutype_snRNA"].astype(str).values, "in_nature_subsample": False})
raw = a.layers["raw"]
C = sp.vstack([sp.csr_matrix(raw[i:i + 50_000]) for i in range(0, a.n_obs, 50_000)])
save(meta, gene_frame(lognorm(C), a.var_names), "SAHA_H_CosMx1K")
a.file.close()

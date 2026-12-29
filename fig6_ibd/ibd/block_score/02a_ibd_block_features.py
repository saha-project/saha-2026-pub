"""K2a: per-block covariates and per-gene features for the cohort 2 IBD epithelial score (R1 M8, R2 minor 11).
Reads (read-only) the same cell-level matrices B_ibd/ibd_biology/01_load.py used:
  C2_CosMx1K   B_ibd/cache/dulai/CosMx_1k_16/{sid}_counts.mtx (+ _genes, _cells, _meta)
  C2_Xenium377 D_platform/spatial_replicability/cache/Xenium_MT_16/...
Writes K_quick/outputs/
  K2_block_cells.csv   per block: n cells, fraction per ct_major, epithelial fraction, epithelial median/mean counts,
                       crypt-like (TA+Stem+Paneth) and surface-like (Absorptive+Goblet) share of epithelium
  K2_gene_features.parquet  per dataset x gene: epithelial detection, epithelial vs non-epithelial CPM ratio
                       (epithelial specificity), crypt-like vs surface-like epithelial CPM ratio (crypt-zone expression)
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import glob, os
from pathlib import Path
import numpy as np, pandas as pd, scipy.io

CR = Path(SAHA_DATA_DIR, "analysis")
OUT = CR / "K_quick/outputs"
NC = pd.read_csv(CR.parent.parent / "Analysis/IBD_integration/Dulai_IBD_data/NC_compare_11122025_meta.csv", encoding="utf-8-sig")
SRC = {"C2_CosMx1K": (CR / "B_ibd/cache/dulai/CosMx_1k_16", "CosMx 1K"),
       "C2_Xenium377": (CR / "D_platform/spatial_replicability/cache/Xenium_MT_16", "Xenium 377 MT")}
CRYPT = {"Transient amplifying", "Stem cell", "Paneth"}
SURF = {"Absorptive epithelial", "Goblet"}

blocks, feats = [], []
for ds, (folder, panel) in SRC.items():
    nc = NC[NC.panel == panel].set_index("sample_id")
    acc = None
    for f in sorted(glob.glob(f"{folder}/*_counts.mtx"), key=lambda x: int(os.path.basename(x).split("_")[0])):
        sid = int(os.path.basename(f).split("_")[0]); d = f[:-len("_counts.mtx")]
        C = scipy.io.mmread(f).T.tocsr()
        genes = open(f"{d}_genes.txt").read().splitlines(); cells = open(f"{d}_cells.txt").read().splitlines()
        m = pd.read_csv(f"{d}_meta.csv").set_index("cell").loc[cells]
        r = nc.loc[sid]; unit = r.block.split()[0] + "_" + r.tissue_type
        lab, sub = m.ct_major.astype(str).to_numpy(), m.ct_minor.astype(str).to_numpy()
        ncount = np.asarray(C.sum(1)).ravel()
        epi = lab == "Epithelial"
        frac = pd.Series(lab).value_counts(normalize=True).add_prefix("frac_").to_dict()
        blocks.append(dict(dataset=ds, unit=unit, tissue=r.tissue_type, state=r.disease_state, n_cells=len(lab),
                           epi_frac=epi.mean(), epi_median_counts=float(np.median(ncount[epi])),
                           epi_mean_counts=float(ncount[epi].mean()), all_median_counts=float(np.median(ncount)),
                           crypt_share_epi=np.isin(sub[epi], list(CRYPT)).mean(),
                           surface_share_epi=np.isin(sub[epi], list(SURF)).mean(),
                           goblet_share_epi=(sub[epi] == "Goblet").mean(), **frac))
        part = pd.DataFrame({
            "epi_sum": np.asarray(C[epi].sum(0)).ravel(), "epi_ndet": np.asarray((C[epi] > 0).sum(0)).ravel(),
            "non_sum": np.asarray(C[~epi].sum(0)).ravel(),
            "crypt_sum": np.asarray(C[epi & np.isin(sub, list(CRYPT))].sum(0)).ravel(),
            "surf_sum": np.asarray(C[epi & np.isin(sub, list(SURF))].sum(0)).ravel()}, index=genes)
        part["n_epi"] = epi.sum()
        acc = part if acc is None else acc.add(part, fill_value=0)
        print(ds, sid, unit, len(lab), "epi", int(epi.sum()), flush=True)
    cpm = lambda s: 1e6 * s / s.sum()
    acc["epi_det"] = acc.epi_ndet / acc.n_epi
    acc["epi_spec"] = np.log2((cpm(acc.epi_sum) + 1) / (cpm(acc.non_sum) + 1))
    acc["crypt_lfc"] = np.log2((cpm(acc.crypt_sum) + 1) / (cpm(acc.surf_sum) + 1))
    feats.append(acc.assign(dataset=ds).rename_axis("gene").reset_index())

B = pd.DataFrame(blocks).fillna(0)
B.to_csv(OUT / "K2_block_cells.csv", index=False)
pd.concat(feats).to_parquet(OUT / "K2_gene_features.parquet", index=False)
print(B.round(3).to_string())

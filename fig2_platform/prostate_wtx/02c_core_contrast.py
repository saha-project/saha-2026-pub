#!/usr/bin/env python
"""Platform-bias-free per-core agreement (local, from per_core_pseudobulk_shared_genes.parquet).

Raw pseudobulk rho is capped by gene-specific probe efficiency differences between the two
platforms (identical in every core). Subtracting each platform's slide-mean log-CPM per
gene removes that term and leaves core-to-core variation, which is what "same block,
same biology" should reproduce. Genes: detected at >= 5 counts per core on both
platforms in >= 80% of cores. Also per-type composition agreement across cores.
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr

E = Path(SAHA_DATA_DIR, "analysis/E_pros_depth"); R = E / "results/a2"
pb = pd.read_parquet(R / "per_core_pseudobulk_shared_genes.parquet")
rows, ctrl = [], []
for s, d in pb.groupby("slide"):
    C = d.pivot(index="gene", columns="core", values="cosmx")
    X = d.pivot(index="gene", columns="core", values="xenium")
    keep = ((C >= 5).mean(1) >= 0.8) & ((X >= 5).mean(1) >= 0.8)
    C, X = C[keep], X[keep]
    lc = np.log2(C / C.sum() * 1e6 + 1); lx = np.log2(X / X.sum() * 1e6 + 1)
    dc = lc.sub(lc.mean(1), axis=0); dx = lx.sub(lx.mean(1), axis=0)
    for k in C.columns:
        rows.append(dict(slide=s, core=k, n_genes=int(keep.sum()),
                         contrast_spearman=spearmanr(dc[k], dx[k])[0],
                         filtered_raw_spearman=spearmanr(C[k], X[k])[0]))
        for j in X.columns:
            ctrl.append(dict(slide=s, cosmx_core=k, xenium_core=j, matched=k == j,
                             rho=spearmanr(dc[k], dx[j])[0]))
out = pd.DataFrame(rows); ctrl = pd.DataFrame(ctrl)
out.to_csv(R / "per_core_contrast_rho.csv", index=False)
ctrl.to_csv(R / "core_by_core_contrast_rho_matrix.csv", index=False)
summ = []
for s, cs in ctrl.groupby("slide"):
    top = cs.loc[cs.groupby("cosmx_core").rho.idxmax()]
    o = out[out.slide == s]
    summ.append(dict(slide=s, n_cores=len(o), n_genes=int(o.n_genes.iloc[0]),
                     contrast_rho_median=o.contrast_spearman.median(),
                     contrast_rho_min=o.contrast_spearman.min(), contrast_rho_max=o.contrast_spearman.max(),
                     mismatched_contrast_rho_median=cs[~cs.matched].rho.median(),
                     core_self_best_match_frac=float((top.cosmx_core == top.xenium_core).mean()),
                     filtered_raw_rho_median=o.filtered_raw_spearman.median()))
summ = pd.DataFrame(summ); summ.to_csv(R / "core_contrast_summary.csv", index=False)
print(summ.round(3).to_string())

pc = pd.read_csv(R / "per_core_cosmx_vs_xenium.csv")
cats = [c.removeprefix("cosmx_frac_") for c in pc if c.startswith("cosmx_frac_")]
comp = pd.DataFrame([dict(type=t, cosmx_mean_frac=pc[f"cosmx_frac_{t}"].mean(),
                          xenium_mean_frac=pc[f"xenium_frac_{t}"].mean(),
                          across_core_pearson=pearsonr(pc[f"cosmx_frac_{t}"], pc[f"xenium_frac_{t}"])[0])
                     for t in cats])
comp.to_csv(R / "composition_per_type_agreement.csv", index=False)
print(comp.round(3).to_string())

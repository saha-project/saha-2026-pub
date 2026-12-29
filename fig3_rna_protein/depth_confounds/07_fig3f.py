"""Figure 3F re-analysis (Referee 2 M6 / M4), 2026-11-23. Local, read-only.

kappa: H_maxfuse/results/M1_maxfuse_label_agreement.csv (7-lineage), as fig4_v3.kappa_table().
Depth per organ, four definitions:
  fig3f_all      median nFeature_RNA over all cells of H_maxfuse/out/rna_obs_extra.parquet (the figure's input)
  maxfuse_qc     same object, QC_flagged == False only (flag present for commercial runs only)
  release_qc     release qc_pass cells, A_verify/s4_qc_violins_all/s4_qc_obs_all.parquet (no flag for TAP-only organs)
  a_verify_fov   A_verify/t04 FOV-pass medians (UCC 1K only), all-cell medians where no FOV flag exists
Instrument generation per organ from Panel (1000plx = pre-commercial TAP). Degenerate-label organs (Referee 2 M2:
largest class dominates / near-zero kappa): BM, LIV, LN, PANC; evaluable: APE, COL, ILE, PROS, STO.
Outputs: outputs/fig3f_per_organ.csv (Table S5 candidate), outputs/fig3f_correlations.csv
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

A = Path(f"{SAHA_DATA_DIR}/analysis")
O = A / "J_referee2/outputs"
k = pd.read_csv(A / "H_maxfuse/results/M1_maxfuse_label_agreement.csv")
t = k[k.level == "7-lineage"].set_index("organ")[["kappa", "n_scored"]].rename(columns={"kappa": "kappa_7lin", "n_scored": "matched_protein_cells"})
o = pd.read_parquet(A / "H_maxfuse/out/rna_obs_extra.parquet", columns=["SAHA_organcode", "nCount_RNA", "nFeature_RNA", "Panel", "QC_flagged"])
o["tap"] = o.Panel == "1000plx"
g = o.groupby("SAHA_organcode")
t["rna_cells_fig3f"] = g.size()
t["frac_cells_TAP"] = g.tap.mean().round(3)
t["instrument"] = t.frac_cells_TAP.map(lambda f: "TAP (pre-commercial)" if f == 1 else ("commercial" if f == 0 else f"mixed ({f:.0%} TAP)"))
t["med_genes_all"] = g.nFeature_RNA.median(); t["med_tx_all"] = g.nCount_RNA.median()
q = o[o.QC_flagged == "False"].groupby("SAHA_organcode")
t["maxfuse_qc_cells"] = q.size(); t["med_genes_maxfuse_qc"] = q.nFeature_RNA.median(); t["med_tx_maxfuse_qc"] = q.nCount_RNA.median()
t["med_genes_commercial_only"] = o[~o.tap].groupby("SAHA_organcode").nFeature_RNA.median()
s = pd.read_parquet(A / "A_verify/s4_qc_violins_all/s4_qc_obs_all.parquet", columns=["organ", "nCount_RNA", "nFeature_RNA", "qc_pass"])
sq = s[s.qc_pass == True].groupby("organ")
t["release_qc_cells"] = sq.size(); t["med_genes_release_qc"] = sq.nFeature_RNA.median(); t["med_tx_release_qc"] = sq.nCount_RNA.median()
v = pd.read_csv(A / "A_verify/t04_median_counts.csv")
code = {"appendix": "APE", "bone_marrow": "BM", "colon": "COL", "ileum": "ILE", "liver": "LIV", "lymph_node": "LN",
        "pancreas": "PANC", "prostate": "PROS", "stomach": "STO"}
fv = v[(v.panel == "UCC 1K") & (v.subset == "FOV_pass")].assign(o=lambda d: d.organ.map(code)).set_index("o")
t["fov_pass_cells_ucc"] = fv.n_cells; t["med_genes_fov_pass_ucc"] = fv.median_genes
t["evaluable_labels"] = ~t.index.isin(["BM", "LIV", "LN", "PANC"])
t = t.sort_values("med_genes_all")
t.round(4).to_csv(O / "fig3f_per_organ.csv")

rows = []
def corr(name, x, subset):
    d = t.loc[subset, ["kappa_7lin", x]].dropna()
    r = spearmanr(d.kappa_7lin, d[x])
    rows.append(dict(analysis=name, depth=x, organs=",".join(d.index), n=len(d), rho=round(r.statistic, 3), p=round(r.pvalue, 4)))
allo, ev = t.index, t.index[t.evaluable_labels]
for x in ["med_genes_all", "med_tx_all", "med_genes_maxfuse_qc", "med_genes_release_qc", "med_genes_commercial_only", "med_genes_fov_pass_ucc"]:
    corr("all 9 organs", x, allo); corr("5 evaluable organs", x, ev)
# QC-pass where a flag exists, all cells otherwise (TAP-only organs have no flag)
t["med_genes_qc_or_all"] = t.med_genes_maxfuse_qc.fillna(t.med_genes_all)
corr("all 9 organs", "med_genes_qc_or_all", allo); corr("5 evaluable organs", "med_genes_qc_or_all", ev)
t["med_genes_fov_or_all"] = t.med_genes_fov_pass_ucc.fillna(t.med_genes_all)
corr("all 9 organs", "med_genes_fov_or_all", allo); corr("5 evaluable organs", "med_genes_fov_or_all", ev)
# commercial-only organs (no TAP cells at all) and organs with any commercial cells
corr("commercial-only organs", "med_genes_all", t.index[t.frac_cells_TAP == 0])
C = pd.DataFrame(rows); C.to_csv(O / "fig3f_correlations.csv", index=False)
pd.set_option("display.width", 250); print(t.round(3).to_string()); print(C.to_string(index=False))

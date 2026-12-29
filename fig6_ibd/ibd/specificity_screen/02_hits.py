"""Specificity scores, hits and permutation expectation from 01_screen.py (rule in 01_screen.py docstring).
Outputs: specificity_per_section.parquet, gene_scores.csv, hits.csv, permutation.csv
"""
import os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NCTRL, TOP, NPERM = 20, 0.02, 1000
MAIN = ["C2_CosMx6K", "C2_Xenium5K", "C1_CosMx6K"]
R = pd.read_parquet(f"{HERE}/per_section_r.parquet")
det = pd.read_csv(f"{HERE}/detection.csv").set_index(["mode", "gene"])
rng = np.random.default_rng(0)
SP, scores, hits, perms = [], [], [], []
for mode in ("epi", "all"):
    for ds in ["C2_CosMx6K", "C2_Xenium5K", "C1_CosMx6K", "SAHA_H_CosMx1K"]:
        sub = R[(R["mode"] == mode) & (R.dataset == ds)]
        if sub.empty:
            continue
        genes = sorted(sub.gene.unique())
        ld = np.log10(det.loc[mode].loc[genes, ds].to_numpy())
        # 20 detection-matched controls per gene, among the genes measured in this dataset
        ctrl = {g: [genes[j] for j in np.argsort(np.abs(ld - ld[i]))[1:NCTRL + 1]] for i, g in enumerate(genes)}
        for sec, s in sub.groupby("section"):
            r = s.set_index("gene").r.reindex(genes)
            rv = r.to_numpy()
            idx = {g: i for i, g in enumerate(genes)}
            cm = np.array([[idx[c] for c in ctrl[g]] for g in genes])
            cr = rv[cm]
            med, iqr = np.nanmedian(cr, 1), np.subtract(*np.nanpercentile(cr, [75, 25], axis=1))
            SP.append(pd.DataFrame(dict(mode=mode, dataset=ds, section=sec, gene=genes, r=rv, ctrl_median=med, ctrl_iqr=iqr,
                                        spec=(rv - med) / np.where(iqr > 0, iqr, np.nan))))
SP = pd.concat(SP, ignore_index=True)
SP.to_parquet(f"{HERE}/specificity_per_section.parquet", index=False)
G = SP.groupby(["mode", "dataset", "gene"]).agg(spec=("spec", "median"), r=("r", "median"),
                                                n_sec=("spec", "size"), n_pos=("spec", lambda v: int((v > 0).sum()))).reset_index()
G.to_csv(f"{HERE}/gene_scores_long.csv", index=False)
out_scores, out_hits, out_perm = [], [], []
for mode in ("epi", "all"):
    W = G[G["mode"] == mode].pivot_table(index="gene", columns="dataset", values=["spec", "r", "n_pos", "n_sec"])
    W.columns = [f"{a}_{b}" for a, b in W.columns]
    W = W.dropna(subset=[f"spec_{d}" for d in MAIN])
    for d in MAIN + ["SAHA_H_CosMx1K"]:
        if f"spec_{d}" in W:
            W[f"pct_{d}"] = W[f"spec_{d}"].rank(pct=True)
    rule = lambda w: (w.pct_C2_CosMx6K >= 1 - TOP) & (w.pct_C2_Xenium5K >= 1 - TOP) & (w.spec_C1_CosMx6K > 0)
    W["HIT"] = rule(W)
    W.insert(0, "mode", mode)
    # permutation: shuffle gene labels within detection deciles, independently per dataset
    dm = det.loc[mode].loc[W.index]
    obs = int(W.HIT.sum())
    cnt, alt = [], {0.05: [], 0.10: []}  # alt thresholds: POST HOC sensitivity, not the pre-stated rule
    for _ in range(NPERM):
        P = pd.DataFrame(index=W.index)
        for d in MAIN:
            bins = pd.qcut(dm[d].rank(method="first"), 10, labels=False)
            v = W[f"spec_{d}"].copy()
            for b in range(10):
                ix = bins.index[bins == b]
                v.loc[ix] = rng.permutation(v.loc[ix].to_numpy())
            P[d] = v
        pct6, pct5 = P["C2_CosMx6K"].rank(pct=True), P["C2_Xenium5K"].rank(pct=True)
        cnt.append(int(((pct6 >= 1 - TOP) & (pct5 >= 1 - TOP) & (P["C1_CosMx6K"] > 0)).sum()))
        for t in alt:
            alt[t].append(int(((pct6 >= 1 - t) & (pct5 >= 1 - t) & (P["C1_CosMx6K"] > 0)).sum()))
    cnt = np.array(cnt)
    for t, v in alt.items():
        v = np.array(v)
        o = int(((W.pct_C2_CosMx6K >= 1 - t) & (W.pct_C2_Xenium5K >= 1 - t) & (W.spec_C1_CosMx6K > 0)).sum())
        W[f"posthoc_top{int(t * 100)}"] = (W.pct_C2_CosMx6K >= 1 - t) & (W.pct_C2_Xenium5K >= 1 - t) & (W.spec_C1_CosMx6K > 0)
        out_perm.append(dict(mode=f"{mode} (post hoc top {int(t * 100)}%)", n_genes=len(W), observed_hits=o, expected_hits=v.mean(),
                             perm_q95=np.quantile(v, .95), p_ge_observed=(1 + (v >= o).sum()) / (1 + NPERM)))
    out_scores.append(W.reset_index())
    out_perm.append(dict(mode=mode, n_genes=len(W), observed_hits=obs, expected_hits=cnt.mean(), perm_q95=np.quantile(cnt, .95),
                         p_ge_observed=(1 + (cnt >= obs).sum()) / (1 + NPERM),
                         top2pct_overlap_6K_5K=int(((W.pct_C2_CosMx6K >= 1 - TOP) & (W.pct_C2_Xenium5K >= 1 - TOP)).sum()),
                         spearman_6K_vs_5K=W.spec_C2_CosMx6K.corr(W.spec_C2_Xenium5K, method="spearman"),
                         spearman_6K_vs_C1=W.spec_C2_CosMx6K.corr(W.spec_C1_CosMx6K, method="spearman"),
                         spearman_5K_vs_C1=W.spec_C2_Xenium5K.corr(W.spec_C1_CosMx6K, method="spearman"),
                         spearman_5K_vs_H=W.spec_C2_Xenium5K.corr(W.get("spec_SAHA_H_CosMx1K"), method="spearman")))
S = pd.concat(out_scores, ignore_index=True)
S.to_csv(f"{HERE}/gene_scores.csv", index=False)
cols = ["mode", "gene"] + [c for c in S.columns if c.startswith(("spec_", "pct_", "n_pos_", "r_"))]
H = S[S.HIT][cols].sort_values(["mode", "spec_C2_Xenium5K"], ascending=[True, False])
H.to_csv(f"{HERE}/hits.csv", index=False)
PH = S[S.posthoc_top10.fillna(False).astype(bool)][cols + ["posthoc_top5"]].sort_values(["mode", "spec_C2_Xenium5K"], ascending=[True, False])
PH.to_csv(f"{HERE}/posthoc_top10_genes.csv", index=False)
Pm = pd.DataFrame(out_perm); Pm.to_csv(f"{HERE}/permutation.csv", index=False)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
print(Pm.round(3).to_string(index=False))
print(H.round(2).to_string(index=False))
print("POST HOC top-10% list:"); print(PH.round(2).to_string(index=False))
for mode in ("epi", "all"):
    s = S[S["mode"] == mode]
    print(f"[{mode}] top 25 by Xenium 5K specificity:")
    print(s.sort_values("spec_C2_Xenium5K", ascending=False).head(25)[cols].round(2).to_string(index=False))
    named = ["DUOX2", "DUOXA2", "LCN2", "PI3", "REG1A", "REG3A", "REG4", "CXCL1", "CXCL8", "CXCL2", "CXCL3", "CXCL5", "NOS2",
             "SAA1", "SAA2", "LYZ", "DMBT1", "CEACAM6", "S100A8", "S100A9", "TNIP3", "IDO1", "C3", "CFB", "SERPINA3", "MMP7",
             "OLFM4", "TFF1", "PLA2G2A", "CHI3L1", "IL1B", "TNF", "MMP9", "MMP12", "CD274", "STAT1", "CXCL9", "CXCL10"]
    print(f"[{mode}] named candidates (if screened):")
    print(s[s.gene.isin(named)].sort_values("spec_C2_Xenium5K", ascending=False)[cols].round(2).to_string(index=False))

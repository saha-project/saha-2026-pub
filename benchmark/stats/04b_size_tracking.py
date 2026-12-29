"""Do T1/T3 targets track cell size or nonspecific signal? (Referee 2 M5.3), 2026-11-23.

Per slide, per target gene (union of T1 and T3 targets in I_depth_benchmark), Pearson over cells between the
log1p(CP10k) target and: log segmented area, log total transcripts (non-control), per-cell negative-probe count
(sum of 50 NegativeN probes, log1p), per-cell SystemControl count (log1p). The negative-probe sum's own correlation with
area / total counts is printed as the reference for what "background-like" looks like.
Output: J/out/target_size_tracking.csv
"""
import os, sys, numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(__file__))
from _common import B, J, lognorm, pear_cols

want = set(pd.read_csv(f"{B}/out/t1/per_gene.csv", usecols=["gene"]).gene) | set(pd.read_csv(f"{B}/out/t3/expr_per_gene.csv", usecols=["gene"]).gene)
rna = ad.read_h5ad(f"{B}/out/rna.h5ad")
g = np.asarray(rna.var_names).astype(str)
neg, sysc = np.char.startswith(g, "Neg"), np.char.startswith(g, "System")
gen = ~(neg | sysc)
C = rna.X.tocsr().astype(np.float32)
Xg = lognorm(C[:, gen]); gg = g[gen]; tc = np.flatnonzero(np.isin(gg, list(want)))
cov = pd.DataFrame(dict(log_area=np.log(rna.obs.area_um2.values + 1), log_total=np.log1p(np.asarray(C[:, gen].sum(1)).ravel()),
                        log_neg=np.log1p(np.asarray(C[:, neg].sum(1)).ravel()), log_sys=np.log1p(np.asarray(C[:, sysc].sum(1)).ravel())))
slide = rna.obs.slide.astype(str).values
rows = []
for s in ["A2", "A3"]:
    m = slide == s; T = Xg[m][:, tc].toarray()
    d = pd.DataFrame(dict(slide=s, gene=gg[tc]))
    for c in cov:
        d[f"r_{c}"] = pear_cols(cov[c].values[m][:, None], T)
    rows.append(d)
    print(s, "neg-sum vs area r", round(np.corrcoef(cov.log_neg[m], cov.log_area[m])[0, 1], 3),
          "| neg-sum vs total r", round(np.corrcoef(cov.log_neg[m], cov.log_total[m])[0, 1], 3), flush=True)
pd.concat(rows).round(4).to_csv(f"{J}/out/target_size_tracking.csv", index=False)
print("ok")

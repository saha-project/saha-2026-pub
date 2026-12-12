"""Per-gene signal vs negative-probe background in the depth tier (Referee 2 M5.3), 2026-11-23.

Per slide, over all RNA cells: mean raw count per cell and detection fraction for every feature, including the
50 NegativeN probes and 260 SystemControl probes. Also the split-half noise ceiling of 07_noise_ceiling.py
(binomial thinning, library = non-control genes, log1p CP10k, Spearman-Brown) computed for the negative probes, to
show how much "reliable signal" pure background gets.
Outputs: J/out/feature_background.csv (slide, feature, kind, mean_count, det_frac),
         J/out/negprobe_ceiling.csv (slide, feature, r_half, reliability, ceiling)
"""
import os, sys, numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(__file__))
from _common import B, J, pear_cols

rna = ad.read_h5ad(f"{B}/out/rna.h5ad")
g = np.asarray(rna.var_names).astype(str)
kind = np.where(np.char.startswith(g, "Neg"), "negative", np.where(np.char.startswith(g, "System"), "system", "gene"))
C = rna.X.tocsr(); slide = rna.obs["slide"].astype(str).values
rows, ceil = [], []
rng = np.random.default_rng(0)
neg = np.flatnonzero(kind == "negative"); gen = kind == "gene"
for s in ["A2", "A3"]:
    Cs = C[slide == s]
    rows.append(pd.DataFrame(dict(slide=s, feature=g, kind=kind, mean_count=np.asarray(Cs.mean(0)).ravel(),
                                  det_frac=np.asarray((Cs > 0).mean(0)).ravel())))
    Ci = Cs.astype(np.int64).tocsr(); A = Ci.copy(); A.data = rng.binomial(Ci.data, 0.5); Bh = (Ci - A).tocsr()

    def ln(M):
        lib = np.asarray(M[:, gen].sum(1)).ravel().astype(np.float64); lib[lib == 0] = 1
        X = (sp.diags(1e4 / lib) @ M[:, neg].astype(np.float64)).toarray(); return np.log1p(X)
    rh = pear_cols(ln(A), ln(Bh)); rel = np.where(rh > 0, 2 * rh / (1 + rh), 0.0)
    ceil.append(pd.DataFrame(dict(slide=s, feature=g[neg], r_half=rh, reliability=rel, ceiling=np.sqrt(rel))))
    print(s, "neg-probe median ceiling", round(float(np.median(np.sqrt(rel))), 3), flush=True)
pd.concat(rows).to_csv(f"{J}/out/feature_background.csv", index=False)
pd.concat(ceil).round(4).to_csv(f"{J}/out/negprobe_ceiling.csv", index=False)
print("ok")

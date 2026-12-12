"""Noise ceiling for per-cell expression targets of T1 and T3 (2026-11-21).

Split-half by binomial thinning: each cell's counts are split 50/50 into halves A and B; both are
log1p(CP10k) on their own library (non-control genes). Per gene and slide, r_half = Pearson(A, B) over cells;
Spearman-Brown reliability rel = 2 r_half / (1 + r_half); ceiling = sqrt(rel), the highest Pearson r any
predictor can reach against the observed (noisy) full-depth target.
Genes: union of targets in out/t1/per_gene.csv and out/t3/expr_per_gene.csv. Cells: all cells of each slide.
Output: out/ceiling/per_gene_ceiling.csv (slide, gene, r_half, reliability, ceiling)
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import os, numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp

B = f"{SAHA_DATA_DIR}/analysis/I_depth_benchmark"
O = f"{B}/out/ceiling"; os.makedirs(O, exist_ok=True)
want = set(pd.read_csv(f"{B}/out/t1/per_gene.csv", usecols=["gene"]).gene) | set(pd.read_csv(f"{B}/out/t3/expr_per_gene.csv", usecols=["gene"]).gene)
rna = ad.read_h5ad(f"{B}/out/rna.h5ad")
g = np.asarray(rna.var_names).astype(str)
ctrl = np.char.startswith(g, "Neg") | np.char.startswith(g, "System") | np.char.startswith(g, "False")
C = rna.X.tocsr()[:, ~ctrl]; g = g[~ctrl]
tcol = np.flatnonzero(np.isin(g, list(want)))
print("target genes", len(tcol), "of", len(want), flush=True)
slide = rna.obs["slide"].astype(str).values
rng = np.random.default_rng(0)


def lognorm_cols(M, cols):
    lib = np.asarray(M.sum(1)).ravel(); lib[lib == 0] = 1
    M = (sp.diags(1e4 / lib) @ M[:, cols]).tocsr(); M.data = np.log1p(M.data); return M.toarray().astype(np.float32)


def pear_cols(P, T):
    P = P - P.mean(0); T = T - T.mean(0)
    return (P * T).sum(0) / np.sqrt((P * P).sum(0) * (T * T).sum(0) + 1e-12)


rows = []
for s in ["A2", "A3"]:
    Cs = C[slide == s].astype(np.int64).tocsr()
    A = Cs.copy(); A.data = rng.binomial(Cs.data, 0.5)
    Bh = (Cs - A).tocsr(); A.eliminate_zeros(); Bh.eliminate_zeros()
    rh = pear_cols(lognorm_cols(A.astype(np.float32), tcol), lognorm_cols(Bh.astype(np.float32), tcol))
    rel = np.where(rh > 0, 2 * rh / (1 + rh), 0.0)
    rows.append(pd.DataFrame(dict(slide=s, gene=g[tcol], r_half=rh, reliability=rel, ceiling=np.sqrt(rel))))
    print(s, "cells", Cs.shape[0], "| median ceiling", round(float(np.median(np.sqrt(rel))), 3), flush=True)
pd.concat(rows).round(4).to_csv(f"{O}/per_gene_ceiling.csv", index=False)
print("ok")

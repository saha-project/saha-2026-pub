"""Task 1 (T1): predict transcriptome-wide expression from the CosMx 1K panel genes (in-silico subset) (2026-11-20).

Input per cell: WTx counts restricted to the UCC 1K genes, renormalised on those genes, log1p(CP10k).
Targets: 2,000 HVGs of the train slide that are NOT on the 1K panel, log1p(CP10k) of the full library.
Folds: train one slide, test the other. Baselines:
  knn30      mean target of the 30 nearest train cells in 50-PC space of the 1K input (train subsampled to 100k)
  ridge_pc50 ridge on 50 PCs of the 1K input
  ridge_1k   ridge on all 1K genes (standardised)
Metrics on the test slide, per target gene: Pearson over cells; Pearson over cores of core means (pseudobulk).
Outputs: out/t1/per_gene.csv, out/t1/summary.csv
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import os, numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import NearestNeighbors

B = f"{SAHA_DATA_DIR}/analysis/I_depth_benchmark"
O = f"{B}/out/t1"; os.makedirs(O, exist_ok=True)
ucc = set(pd.read_csv(f"{SAHA_DATA_DIR}/analysis/E_pros_depth/out/ucc1k_genes.txt", header=None)[0].astype(str))
rna = ad.read_h5ad(f"{B}/out/rna.h5ad")
genes = np.asarray(rna.var_names)
is_ctrl = np.char.startswith(genes.astype(str), "Neg") | np.char.startswith(genes.astype(str), "System") | np.char.startswith(genes.astype(str), "False")
panel = np.array([g in ucc for g in genes]) & ~is_ctrl
print("genes", len(genes), "| 1K panel genes present", int(panel.sum()), "| controls", int(is_ctrl.sum()), flush=True)
C = rna.X.tocsr().astype(np.float32)
C = C[:, ~is_ctrl]; genes = genes[~is_ctrl]; panel = panel[~is_ctrl]


def lognorm(M):
    lib = np.asarray(M.sum(1)).ravel(); lib[lib == 0] = 1
    M = sp.diags(1e4 / lib) @ M; M.data = np.log1p(M.data); return M.tocsr()


Xin = lognorm(C[:, panel]); Xall = lognorm(C)
slide = rna.obs["slide"].astype(str).values; core = rna.obs["core_id"].astype(str).values


def pear_cols(P, T):
    P = P - P.mean(0); T = T - T.mean(0)
    return (P * T).sum(0) / np.sqrt((P * P).sum(0) * (T * T).sum(0) + 1e-12)


rows = []
rng = np.random.default_rng(0)
for tr, te in [("A2", "A3"), ("A3", "A2")]:
    itr, ite = slide == tr, slide == te
    Atr = Xall[itr]
    m1 = np.asarray(Atr.mean(0)).ravel(); m2 = np.asarray(Atr.multiply(Atr).mean(0)).ravel()
    var = np.where(panel, -np.inf, m2 - m1 ** 2)
    tg = np.argsort(-var)[:2000]
    Ttr, Tte = Xall[itr][:, tg].toarray(), Xall[ite][:, tg].toarray()
    svd = TruncatedSVD(50, random_state=0).fit(Xin[itr])
    Ztr, Zte = svd.transform(Xin[itr]), svd.transform(Xin[ite])
    mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-6; Ztr, Zte = (Ztr - mu) / sd, (Zte - mu) / sd
    preds = {}
    ref = rng.choice(len(Ztr), min(100000, len(Ztr)), replace=False)
    nn = NearestNeighbors(n_neighbors=30, n_jobs=8).fit(Ztr[ref])
    _, nb = nn.kneighbors(Zte)
    Tref = Ttr[ref]
    W = sp.csr_matrix((np.full(nb.size, 1 / 30, np.float32), nb.ravel(), np.arange(0, nb.size + 1, 30)), shape=(len(nb), len(ref)))
    preds["knn30"] = np.asarray(W @ Tref)
    preds["ridge_pc50"] = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(Ztr, Ttr).predict(Zte)
    Dtr, Dte = Xin[itr].toarray(), Xin[ite].toarray()
    mu, sd = Dtr.mean(0), Dtr.std(0) + 1e-6
    preds["ridge_1k"] = RidgeCV(alphas=np.logspace(0, 5, 11)).fit((Dtr - mu) / sd, Ttr).predict((Dte - mu) / sd)
    cte = core[ite]; okc = ~pd.Series(cte).str.endswith("none").values
    for name, P in preds.items():
        r = pear_cols(P, Tte)
        pb_t = pd.DataFrame(Tte[okc]).groupby(cte[okc]).mean(); pb_p = pd.DataFrame(P[okc]).groupby(cte[okc]).mean()
        rpb = pear_cols(pb_p.values, pb_t.loc[pb_p.index].values)
        rows += [dict(fold=f"{tr}->{te}", model=name, gene=genes[tg[j]], pearson=float(r[j]), core_pseudobulk_pearson=float(rpb[j]),
                      mean_expr=float(m1[tg[j]])) for j in range(len(tg))]
        print(f"{tr}->{te} {name}: median per-cell r {np.nanmedian(r):.3f} | median core r {np.nanmedian(rpb):.3f}", flush=True)
M = pd.DataFrame(rows); M.to_csv(f"{O}/per_gene.csv", index=False)
S = M.groupby(["fold", "model"]).agg(median_pearson=("pearson", "median"), median_core=("core_pseudobulk_pearson", "median")).round(3)
S.to_csv(f"{O}/summary.csv"); print(S.to_string())

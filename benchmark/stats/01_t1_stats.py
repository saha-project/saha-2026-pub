"""T1 re-run for Referee 2 (M5.1 seeds/CIs, M5.4 cell-type-mean baseline). As I_depth_benchmark/scripts/06.

Models: knn30 and ridge_pc50 for SVD seeds 0-4 (knn also re-draws its 100k reference subsample), ridge_1k (seed-free),
celltype_mean (train-slide mean target per curated ref_type, Unresolved its own class; uses test labels = reference).
Output: J/out/t1_stats.parquet (per test core x target sufficient stats).
"""
import os, sys, numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import NearestNeighbors
sys.path.insert(0, os.path.dirname(__file__))
from _common import B, J, FOLDS, SEEDS, lognorm, pear_cols, group_stats

os.makedirs(f"{J}/out", exist_ok=True)
ucc = set(pd.read_csv(f"{B}/../E_pros_depth/out/ucc1k_genes.txt", header=None)[0].astype(str))
rna = ad.read_h5ad(f"{B}/out/rna.h5ad")
genes = np.asarray(rna.var_names).astype(str)
ctrl = np.char.startswith(genes, "Neg") | np.char.startswith(genes, "System") | np.char.startswith(genes, "False")
C = rna.X.tocsr().astype(np.float32)[:, ~ctrl]; genes = genes[~ctrl]; panel = np.isin(genes, list(ucc))
Xin, Xall = lognorm(C[:, panel]), lognorm(C)
slide = rna.obs["slide"].astype(str).values; core = rna.obs["core_id"].astype(str).values
ctype = rna.obs["ref_type"].astype(str).values
out = []
for tr, te in FOLDS:
    itr, ite = slide == tr, slide == te; fold = f"{tr}->{te}"
    A = Xall[itr]; m1 = np.asarray(A.mean(0)).ravel(); m2 = np.asarray(A.multiply(A).mean(0)).ravel()
    tg = np.argsort(-np.where(panel, -np.inf, m2 - m1 ** 2))[:2000]
    Ttr, Tte = Xall[itr][:, tg].toarray(), Xall[ite][:, tg].toarray()
    add = lambda P, model, seed: out.append(group_stats(P, Tte, core[ite], genes[tg], fold=fold, model=model, seed=seed))
    tm = pd.DataFrame(Ttr).groupby(ctype[itr]).mean()
    cm = tm.reindex(ctype[ite]).values
    add(np.where(np.isnan(cm), Ttr.mean(0)[None, :], cm), "celltype_mean", 0)
    for s in SEEDS:
        svd = TruncatedSVD(50, random_state=s).fit(Xin[itr])
        Ztr, Zte = svd.transform(Xin[itr]), svd.transform(Xin[ite])
        mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-6; Ztr, Zte = (Ztr - mu) / sd, (Zte - mu) / sd
        ref = np.random.default_rng(s).choice(len(Ztr), min(100000, len(Ztr)), replace=False)
        _, nb = NearestNeighbors(n_neighbors=30, n_jobs=8).fit(Ztr[ref]).kneighbors(Zte)
        W = sp.csr_matrix((np.full(nb.size, 1 / 30, np.float32), nb.ravel(), np.arange(0, nb.size + 1, 30)), shape=(len(nb), len(ref)))
        add(np.asarray(W @ Ttr[ref]), "knn30", s)
        P = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(Ztr, Ttr).predict(Zte); add(P, "ridge_pc50", s)
        print(fold, "seed", s, "ridge_pc50 median r", round(float(np.nanmedian(pear_cols(P, Tte))), 4), flush=True)
    Dtr, Dte = Xin[itr].toarray(), Xin[ite].toarray(); mu, sd = Dtr.mean(0), Dtr.std(0) + 1e-6
    add(RidgeCV(alphas=np.logspace(0, 5, 11)).fit((Dtr - mu) / sd, Ttr).predict((Dte - mu) / sd), "ridge_1k", 0)
pd.concat(out).to_parquet(f"{J}/out/t1_stats.parquet", index=False)
print("ok")

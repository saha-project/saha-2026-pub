"""T2 re-run for Referee 2 (M5.1 seeds/CIs, M5.2 match distance, M5.4 neighbourhood-smoothed RNA). As 04_task2.

Models: celltype_mean, matched_gene, ridge_pca50 (SVD seeds 0-4), ridge_hvg2000, and ridge_hvg2000 on spatially
smoothed RNA (mean log-normalised expression of all RNA cells within 10 or 20 um, self included; computed within slide
on all 386k RNA cells, so unmatched neighbours count). Stats are grouped by test core x pair-distance bin
(d <= 1 um, 1 < d <= 3 um), so the bins can be analysed separately or summed.
Output: J/out/t2_stats.parquet
"""
import importlib.util, os, sys, numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import radius_neighbors_graph
sys.path.insert(0, os.path.dirname(__file__))
from _common import B, J, FOLDS, SEEDS, lognorm, pear_cols, group_stats

spec = importlib.util.spec_from_file_location("rp", f"{B}/../E_pros_depth/scripts/03_rna_protein.py")
rp = importlib.util.module_from_spec(spec); spec.loader.exec_module(rp)
prot = ad.read_h5ad(f"{B}/out/protein.h5ad")
prot = prot[:, (prot.var["kind"] == "target") & ~prot.var_names.isin(["Ms IgG1", "Rb IgG"])].copy()
rna = ad.read_h5ad(f"{B}/out/rna.h5ad")
genes = rna.var_names
Xfull = lognorm(rna.X.tocsr().astype(np.float32))           # all RNA cells (for smoothing)
pos_full = rna.obs[["x_um", "y_um"]].values; sl_full = rna.obs["slide"].astype(str).values
rowof = pd.Series(np.arange(rna.n_obs), index=rna.obs_names)
mrow = rowof.loc[prot.obs_names].values                     # matched cells' rows in the full table
X = Xfull[mrow]                                             # == 04's X (per-cell normalisation)
Y = np.log1p(np.asarray(prot.X, dtype=np.float32))
slide = prot.obs["slide"].astype(str).values; ctype = prot.obs["ref_type"].astype(str).values
d = prot.obs["dist_um"].values
grp = prot.obs["core_id"].astype(str).values + "|" + np.where(d <= 1.0, "le1", "1to3")
gmap = {}
for pr in prot.var_names:
    g = rp.P2G.get(pr)
    if g is None:
        continue
    g = g if g in genes else next((a for a in rp.ALIASES.get(g, []) if a in genes), None)
    if g is not None:
        gmap[pr] = g
zs = lambda M: (M - M.mean(0)) / (M.std(0) + 1e-6)
markers = np.asarray(prot.var_names)


def smooth(cols, radius):
    """Smoothed expression of `cols` for the matched cells (rows mrow)."""
    S = np.zeros((len(mrow), len(cols)), np.float32)
    for s in ["A2", "A3"]:
        ii = np.flatnonzero(sl_full == s)
        G = radius_neighbors_graph(pos_full[ii], radius, mode="connectivity", include_self=True, n_jobs=8).tocsr()
        G = sp.diags(1 / np.asarray(G.sum(1)).ravel()) @ G
        want = np.flatnonzero(sl_full[mrow] == s)
        loc = pd.Series(np.arange(len(ii)), index=ii).loc[mrow[want]].values
        S[want] = (G[loc] @ Xfull[ii][:, cols]).toarray()
    return S


out = []
for tr, te in FOLDS:
    itr, ite = slide == tr, slide == te; fold = f"{tr}->{te}"
    Ytr, Yte = zs(Y[itr]), Y[ite]
    add = lambda P, model, seed: out.append(group_stats(P, Yte, grp[ite], markers, fold=fold, model=model, seed=seed))
    Xtr, Xte = X[itr], X[ite]
    m = np.asarray(Xtr.mean(0)).ravel(); m2 = np.asarray(Xtr.multiply(Xtr).mean(0)).ravel()
    hv = np.argsort(-(m2 - m ** 2))[:2000]
    extra = [genes.get_loc(g) for g in gmap.values() if genes.get_loc(g) not in set(hv)]
    cols = np.r_[hv, extra]
    tm = pd.DataFrame(Ytr).groupby(ctype[itr]).mean(); cm = tm.reindex(ctype[ite]).values
    add(np.where(np.isnan(cm), Ytr.mean(0)[None, :], cm), "celltype_mean", 0)
    mg = np.zeros(Yte.shape, np.float32); ok = np.array([pr in gmap for pr in markers])
    for j, pr in enumerate(markers):
        if pr in gmap:
            mg[:, j] = Xte[:, genes.get_loc(gmap[pr])].toarray().ravel()
    out.append(group_stats(mg[:, ok], Yte[:, ok], grp[ite], markers[ok], fold=fold, model="matched_gene", seed=0))
    for s in SEEDS:
        svd = TruncatedSVD(50, random_state=s).fit(Xtr[:, hv])
        Ztr, Zte = svd.transform(Xtr[:, hv]), svd.transform(Xte[:, hv]); mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-6
        P = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit((Ztr - mu) / sd, Ytr).predict((Zte - mu) / sd); add(P, "ridge_pca50", s)
    Dtr, Dte = Xtr[:, cols].toarray(), Xte[:, cols].toarray(); mu, sd = Dtr.mean(0), Dtr.std(0) + 1e-6
    P = RidgeCV(alphas=np.logspace(0, 5, 11)).fit((Dtr - mu) / sd, Ytr).predict((Dte - mu) / sd); add(P, "ridge_hvg2000", 0)
    print(fold, "ridge_hvg2000 median r", round(float(np.median(pear_cols(P, Yte))), 4), flush=True)
    for rad in (10, 20):
        Sm = smooth(cols, rad); Dtr, Dte = Sm[itr], Sm[ite]; mu, sd = Dtr.mean(0), Dtr.std(0) + 1e-6
        P = RidgeCV(alphas=np.logspace(0, 5, 11)).fit((Dtr - mu) / sd, Ytr).predict((Dte - mu) / sd)
        add(P, f"ridge_hvg2000_smooth{rad}um", 0)
        print(fold, f"smooth{rad} median r", round(float(np.median(pear_cols(P, Yte))), 4), flush=True)
pd.concat(out).to_parquet(f"{J}/out/t2_stats.parquet", index=False)
pd.Series(gmap).rename("gene").to_csv(f"{J}/out/t2_marker_gene_map.csv")
print("ok")

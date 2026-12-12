"""Task 2 (T2): predict same-section protein from whole-transcriptome RNA in position-matched cells (2026-11-20).

Cells: RNA cells with a protein partner within 3 um (out/protein.h5ad, 284,059). Targets: 62 protein markers
(64 targets minus the Ms IgG1 / Rb IgG isotype controls; morphology channels excluded), log1p(mean intensity),
z-scored within slide for training (slides differ in staining/imaging scale). Folds: train one slide, test the other.
Baselines
  B0 celltype_mean   train-slide mean per curated ref_type (uses labels on the test slide; a reference, not a model)
  B1 matched_gene    log-normalised expression of the protein's own gene (no training)
  B2 ridge_pca50     ridge on 50 truncated-SVD components of 2,000 train-slide HVGs
  B3 ridge_hvg2000   ridge on the 2,000 HVGs (+ any mapped genes not among them)
Metrics on the test slide, per marker: Pearson and Spearman over cells; Pearson of cell-type means (pseudobulk).
Markers are split by the RNA detection rate of their gene (>= 10% of cells vs < 10%).
Outputs: out/t2/metrics_per_marker.csv, out/t2/summary.csv
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import importlib.util, os, numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import RidgeCV

B = f"{SAHA_DATA_DIR}/analysis/I_depth_benchmark"
O = f"{B}/out/t2"; os.makedirs(O, exist_ok=True)
spec = importlib.util.spec_from_file_location(
    "rp", f"{SAHA_DATA_DIR}/analysis/E_pros_depth/scripts/03_rna_protein.py")
rp = importlib.util.module_from_spec(spec); spec.loader.exec_module(rp)
P2G, ALIASES = rp.P2G, rp.ALIASES

prot = ad.read_h5ad(f"{B}/out/protein.h5ad")
prot = prot[:, (prot.var["kind"] == "target") & ~prot.var_names.isin(["Ms IgG1", "Rb IgG"])].copy()
rna = ad.read_h5ad(f"{B}/out/rna.h5ad")
rna = rna[prot.obs_names].copy()
genes = rna.var_names
X = rna.X.tocsr().astype(np.float32)
lib = np.asarray(X.sum(1)).ravel(); lib[lib == 0] = 1
X = sp.diags(1e4 / lib) @ X; X.data = np.log1p(X.data)
Y = np.log1p(np.asarray(prot.X, dtype=np.float32))
slide = prot.obs["slide"].astype(str).values
ctype = prot.obs["ref_type"].astype(str).values
gmap = {}
for pr in prot.var_names:
    g = P2G.get(pr)
    if g is None:
        continue
    g = g if g in genes else next((a for a in ALIASES.get(g, []) if a in genes), None)
    if g is not None:
        gmap[pr] = g
det = {pr: float((X[:, genes.get_loc(g)] > 0).mean()) for pr, g in gmap.items()}
print("markers", prot.n_vars, "| mapped to a gene", len(gmap), "| cells", prot.n_obs, flush=True)


def zs(M):
    return (M - M.mean(0)) / (M.std(0) + 1e-6)


def hvgs(Xtr, n=2000):
    m = np.asarray(Xtr.mean(0)).ravel(); m2 = np.asarray(Xtr.multiply(Xtr).mean(0)).ravel()
    return np.argsort(-(m2 - m ** 2))[:n]


def pear(a, b):
    a = a - a.mean(); b = b - b.mean(); d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else np.nan


rows = []
for tr, te in [("A2", "A3"), ("A3", "A2")]:
    itr, ite = slide == tr, slide == te
    Ytr, Yte = zs(Y[itr]), Y[ite]
    Xtr, Xte = X[itr], X[ite]
    hv = hvgs(Xtr)
    extra = [genes.get_loc(g) for g in gmap.values() if genes.get_loc(g) not in set(hv)]
    cols = np.r_[hv, extra]
    preds = {}
    # B0 cell-type mean
    tmeans = pd.DataFrame(Ytr).groupby(ctype[itr]).mean()
    gm = Ytr.mean(0)
    cm = tmeans.reindex(ctype[ite]).values
    preds["celltype_mean"] = np.where(np.isnan(cm), gm[None, :], cm)
    # B1 matched gene (only for mapped markers)
    mg = np.full(Yte.shape, np.nan, dtype=np.float32)
    for j, pr in enumerate(prot.var_names):
        if pr in gmap:
            mg[:, j] = Xte[:, genes.get_loc(gmap[pr])].toarray().ravel()
    preds["matched_gene"] = mg
    # B2 ridge on 50 SVD components
    svd = TruncatedSVD(50, random_state=0).fit(Xtr[:, hv])
    Ztr, Zte = svd.transform(Xtr[:, hv]), svd.transform(Xte[:, hv])
    mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-6
    r2 = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit((Ztr - mu) / sd, Ytr)
    preds["ridge_pca50"] = r2.predict((Zte - mu) / sd)
    # B3 ridge on HVGs (+ mapped genes)
    Dtr, Dte = Xtr[:, cols].toarray(), Xte[:, cols].toarray()
    mu, sd = Dtr.mean(0), Dtr.std(0) + 1e-6
    r3 = RidgeCV(alphas=np.logspace(0, 5, 11)).fit((Dtr - mu) / sd, Ytr)
    preds["ridge_hvg2000"] = r3.predict((Dte - mu) / sd)
    print(f"{tr}->{te}: ridge alphas pca50={r2.alpha_:.3g} hvg={r3.alpha_:.3g}", flush=True)
    ct_te = ctype[ite]; res = ct_te != "Unresolved"
    for name, P in preds.items():
        for j, pr in enumerate(prot.var_names):
            p = P[:, j]
            if np.isnan(p).all():
                continue
            pb_t = pd.Series(Yte[res, j]).groupby(ct_te[res]).mean()
            pb_p = pd.Series(p[res]).groupby(ct_te[res]).mean()
            rows.append(dict(fold=f"{tr}->{te}", baseline=name, marker=pr, gene=gmap.get(pr),
                             gene_detection=det.get(pr, np.nan), pearson=pear(p, Yte[:, j]),
                             spearman=float(spearmanr(p, Yte[:, j]).correlation),
                             pseudobulk_pearson=pear(pb_p.values, pb_t.loc[pb_p.index].values)))
M = pd.DataFrame(rows)
M["detection_class"] = np.where(M.gene_detection >= 0.10, ">=10%", np.where(M.gene_detection.notna(), "<10%", "unmapped"))
M.to_csv(f"{O}/metrics_per_marker.csv", index=False)
S = (M.groupby(["fold", "baseline", "detection_class"])
       .agg(markers=("marker", "size"), median_pearson=("pearson", "median"),
            median_spearman=("spearman", "median"), median_pseudobulk=("pseudobulk_pearson", "median")).round(3))
S.to_csv(f"{O}/summary.csv")
print(S.to_string())
print(M.groupby(["fold", "baseline"]).pearson.median().round(3).unstack(0).to_string())

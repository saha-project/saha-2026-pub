"""B2. Task 3 nuclear-morphology baseline (Referee 2 M5.4). Identical to J_referee2/scripts/03_t3_stats.py (cells, folds,
labels, 200 HVG targets, balanced logistic on <=80k train cells, RidgeCV expression, per-core sufficient statistics),
with nuclear features from B1_nuclei.py. Features standardised on the train slide, no PCA (as for position/area).
Cells without a matched nucleus: features set to the train-slide median, has_nucleus = 0.
Models: nuclear, nuclear+position+area, position+area (re-run as in-script reference), own (UNI2, seed 0, reproduction check).
Outputs: N_optional/out/t3_ct_confusion.parquet, t3_expr_stats.parquet
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import glob, os, sys, numpy as np, pandas as pd, anndata as ad
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import f1_score
from sklearn.neighbors import KDTree
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, f"{SAHA_DATA_DIR}/analysis/J_referee2/scripts")
from _common import B, FOLDS, lognorm, pear_cols, group_stats
N = f"{SAHA_DATA_DIR}/analysis/N_optional/out"

E = f"{B}/out/he_embed"
idx = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{E}/he_index_shard*of08.csv.gz"))], ignore_index=True)
own = np.concatenate([np.load(f) for f in sorted(glob.glob(f"{E}/uni2_56um_shard*of08.npy"))]).astype(np.float32)
cells = pd.read_parquet(f"{B}/out/cells.parquet", columns=["slide", "core_id", "ref_type", "x_um", "y_um", "area_um2"])
# position / density features from all RNA cells of each slide
cells["d_center"] = np.nan; cells["d_center_rel"] = np.nan; cells["dens20"] = 0.0; cells["dens50"] = 0.0
for s in ["A2", "A3"]:
    m = cells.slide == s; xy = cells.loc[m, ["x_um", "y_um"]].values; t = KDTree(xy)
    cells.loc[m, "dens20"] = t.query_radius(xy, 20, count_only=True); cells.loc[m, "dens50"] = t.query_radius(xy, 50, count_only=True)
for c, g in cells.groupby("core_id"):
    dd = np.hypot(g.x_um - g.x_um.mean(), g.y_um - g.y_um.mean())
    cells.loc[g.index, "d_center"] = dd; cells.loc[g.index, "d_center_rel"] = dd / max(np.quantile(dd, 0.95), 1)
idx = idx.join(cells.drop(columns="slide"), on="rna_cell")
keep = idx.on_tissue.values; idx = idx[keep].reset_index(drop=True); own = own[keep]
slide = idx.slide.astype(str).values; ctype = idx.ref_type.astype(str).values; core = idx.core_id.astype(str).values
posf = idx[["d_center", "d_center_rel", "dens20", "dens50"]].values.astype(np.float32)
areaf = np.log(idx[["area_um2"]].values.astype(np.float32) + 1)
NF = pd.read_csv(f"{N}/nuclear_features.csv.gz", index_col=0).reindex(idx.rna_cell.values)
assert NF.has_nucleus.notna().all(), "cells missing from nuclear_features"
for c in ["area", "perimeter", "major_axis_length", "minor_axis_length", "n_nuc_20um", "mean_nuc_area_20um"]:
    NF[c] = np.log1p(NF[c])
nucf_raw = NF.values.astype(np.float32)
print("nuclear features", NF.shape, "| has nucleus", float(NF.has_nucleus.mean()), flush=True)
rna = ad.read_h5ad(f"{B}/out/rna.h5ad"); genes = np.asarray(rna.var_names)
X = lognorm(rna[idx.rna_cell.values].X.tocsr().astype(np.float32)); del rna
rng0 = np.random.default_rng(0)
conf, ex = [], []

for tr, te in FOLDS:
    itr, ite = slide == tr, slide == te; fold = f"{tr}->{te}"
    m1 = np.asarray(X[itr].mean(0)).ravel(); m2 = np.asarray(X[itr].multiply(X[itr]).mean(0)).ravel()
    hv = np.argsort(-(m2 - m1 ** 2))[:200]
    Ttr, Tte = X[itr][:, hv].toarray(), X[ite][:, hv].toarray()
    ltr = ctype[itr] != "Unresolved"; lte = ctype[ite] != "Unresolved"
    y = ctype[ite][lte]; cte = core[ite]

    def record(pred_ct, P, model, seed):
        if pred_ct is not None:
            conf.append(pd.DataFrame(dict(core=cte[lte], true=y, pred=pred_ct)).value_counts().rename("n").reset_index()
                        .assign(fold=fold, model=model, seed=seed))
        if P is not None:
            ex.append(group_stats(P, Tte, cte, genes[hv], fold=fold, model=model, seed=seed))
        f1 = f1_score(y, pred_ct, average="macro") if pred_ct is not None else np.nan
        r = np.median(pear_cols(P, Tte)) if P is not None else np.nan
        print(f"{fold} {model} s{seed}: macro-F1 {f1:.4f} | expr median r {r:.4f}", flush=True)

    def fit(Z, model, seed, pca=True):
        mu, sd = Z[itr].mean(0), Z[itr].std(0) + 1e-6
        Ztr, Zte = (Z[itr] - mu) / sd, (Z[ite] - mu) / sd
        if pca:
            p = PCA(256, random_state=seed).fit(Ztr); Ztr, Zte = p.transform(Ztr), p.transform(Zte)
        sub = np.flatnonzero(ltr)
        sub = np.random.default_rng(seed).choice(sub, min(80000, len(sub)), replace=False)
        clf = LogisticRegression(max_iter=500, C=1.0, class_weight="balanced", n_jobs=8).fit(Ztr[sub], ctype[itr][sub])
        P = RidgeCV(alphas=np.logspace(0, 5, 11)).fit(Ztr, Ttr).predict(Zte)
        record(clf.predict(Zte[lte]), P, model, seed)

    maj = pd.Series(ctype[itr][ltr]).mode()[0]
    record(np.full(len(y), maj, dtype=object), None, "majority", 0)
    med = np.nanmedian(nucf_raw[itr], 0); nucf = np.where(np.isnan(nucf_raw), med, nucf_raw).astype(np.float32)  # train-slide median fill
    fit(nucf, "nuclear", 0, pca=False)
    fit(np.hstack([nucf, posf, areaf]), "nuclear+position+area", 0, pca=False)
    fit(np.hstack([posf, areaf]), "position+area", 0, pca=False)
    fit(own, "own", 0)

pd.concat(conf).to_parquet(f"{N}/t3_ct_confusion.parquet", index=False)
pd.concat(ex).to_parquet(f"{N}/t3_expr_stats.parquet", index=False)
print("ok")

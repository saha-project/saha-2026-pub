"""T3 controls (2026-11-21): class-balanced classifier and a surroundings-only control.

Same folds, cells (on tissue), labels, PCA-256 and 200 HVG targets as 05_task3_he.py.
Feature sets (UNI2-h, 56 um crops):
  own          the cell's own crop embedding
  surround     mean embedding of cells 40-80 um away (their 56 um crops do not contain the centre cell)
  own+surround concatenation
  random       random embedding (control)
Cell type: multinomial logistic regression, class_weight="balanced". Expression: ridge.
Outputs: out/t3_controls/{celltype_summary,celltype_per_type,expr_per_gene}.csv
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import glob, os, numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import f1_score, balanced_accuracy_score
from sklearn.neighbors import radius_neighbors_graph

B = f"{SAHA_DATA_DIR}/analysis/I_depth_benchmark"
E = f"{B}/out/he_embed"; O = f"{B}/out/t3_controls"; os.makedirs(O, exist_ok=True)
R_IN, R_OUT = 40.0, 80.0
idx = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{E}/he_index_shard*of08.csv.gz"))], ignore_index=True)
own = np.concatenate([np.load(f) for f in sorted(glob.glob(f"{E}/uni2_56um_shard*of08.npy"))]).astype(np.float32)
assert len(own) == len(idx) and idx.rna_cell.is_unique
cells = pd.read_parquet(f"{B}/out/cells.parquet", columns=["ref_type", "x_um", "y_um"])
idx = idx.join(cells, on="rna_cell")
keep = idx.on_tissue.values
idx = idx[keep].reset_index(drop=True); own = own[keep]
slide = idx.slide.astype(str).values; ctype = idx.ref_type.astype(str).values

# surroundings: row-normalised annulus graph within each slide
sur = np.zeros_like(own); nsur = np.zeros(len(idx), int)
for s in ["A2", "A3"]:
    ii = np.flatnonzero(slide == s)
    G = radius_neighbors_graph(idx.loc[ii, ["x_um", "y_um"]].values, R_OUT, mode="distance", n_jobs=8).tocsr()
    G.data = (G.data >= R_IN).astype(np.float32); G.eliminate_zeros()
    n = np.asarray(G.sum(1)).ravel(); nsur[ii] = n
    sur[ii] = (sp.diags(1 / np.maximum(n, 1)) @ G) @ own[ii]
print("cells", len(idx), "| median cells in annulus", int(np.median(nsur)), "| none", int((nsur == 0).sum()), flush=True)
rng = np.random.default_rng(0)
feats = {"own": own, "surround": sur, "own+surround": np.hstack([own, sur]),
         "random": rng.standard_normal((len(idx), own.shape[1])).astype(np.float32)}

rna = ad.read_h5ad(f"{B}/out/rna.h5ad")[idx.rna_cell.values]
X = rna.X.tocsr().astype(np.float32)
lib = np.asarray(X.sum(1)).ravel(); lib[lib == 0] = 1
X = sp.diags(1e4 / lib) @ X; X.data = np.log1p(X.data); X = X.tocsr()
genes = np.asarray(rna.var_names)


def pear_cols(P, T):
    P = P - P.mean(0); T = T - T.mean(0)
    return (P * T).sum(0) / np.sqrt((P * P).sum(0) * (T * T).sum(0) + 1e-12)


ct_rows, pt_rows, ex_rows = [], [], []
for tr, te in [("A2", "A3"), ("A3", "A2")]:
    itr, ite = slide == tr, slide == te
    m1 = np.asarray(X[itr].mean(0)).ravel(); m2 = np.asarray(X[itr].multiply(X[itr]).mean(0)).ravel()
    hv = np.argsort(-(m2 - m1 ** 2))[:200]
    Ttr, Tte = X[itr][:, hv].toarray(), X[ite][:, hv].toarray()
    ltr = ctype[itr] != "Unresolved"; lte = ctype[ite] != "Unresolved"
    sub = np.flatnonzero(ltr)
    if len(sub) > 80000:
        sub = rng.choice(sub, 80000, replace=False)
    for name, Z in feats.items():
        mu, sd = Z[itr].mean(0), Z[itr].std(0) + 1e-6
        pca = PCA(256, random_state=0).fit((Z[itr] - mu) / sd)
        Ptr, Pte = pca.transform((Z[itr] - mu) / sd), pca.transform((Z[ite] - mu) / sd)
        clf = LogisticRegression(max_iter=500, C=1.0, class_weight="balanced", n_jobs=8).fit(Ptr[sub], ctype[itr][sub])
        y = ctype[ite][lte]; pred = clf.predict(Pte[lte])
        ct_rows.append(dict(fold=f"{tr}->{te}", model=name, weighting="balanced", macro_f1=f1_score(y, pred, average="macro"),
                            balanced_acc=balanced_accuracy_score(y, pred), n_test=int(lte.sum())))
        pt_rows += [dict(fold=f"{tr}->{te}", model=name, cell_type=c, f1=f, n_test=int((y == c).sum()))
                    for c, f in zip(clf.classes_, f1_score(y, pred, average=None, labels=clf.classes_))]
        P = RidgeCV(alphas=np.logspace(0, 5, 11)).fit(Ptr, Ttr).predict(Pte)
        r = pear_cols(P, Tte)
        pb_t = pd.DataFrame(Tte[lte]).groupby(y).mean(); pb_p = pd.DataFrame(P[lte]).groupby(y).mean()
        rpb = pear_cols(pb_p.values, pb_t.loc[pb_p.index].values)
        ex_rows += [dict(fold=f"{tr}->{te}", model=name, gene=genes[hv[j]], pearson=float(r[j]), pseudobulk_pearson=float(rpb[j]))
                    for j in range(len(hv))]
        print(f"{tr}->{te} {name}: macro-F1 {ct_rows[-1]['macro_f1']:.3f} | bal-acc {ct_rows[-1]['balanced_acc']:.3f} | expr median r {np.nanmedian(r):.3f}", flush=True)
pd.DataFrame(ct_rows).round(4).to_csv(f"{O}/celltype_summary.csv", index=False)
pd.DataFrame(pt_rows).round(4).to_csv(f"{O}/celltype_per_type.csv", index=False)
pd.DataFrame(ex_rows).to_csv(f"{O}/expr_per_gene.csv", index=False)
print(pd.DataFrame(ct_rows).round(3).to_string())

"""Task 3 (T3): predict cell identity and expression from the same-section H&E around each cell (2026-11-20).

Inputs: out/he_embed/{uni2_112um,uni2_56um,conch_112um}_shardXXof08.npy + he_index shards (merged here),
out/cells.parquet (curated labels), out/rna.h5ad (counts). Cells: centre on tissue (on_tissue flag).
Folds: train one slide, test the other (patient-disjoint).
 (a) cell type: 10 curated types (Unresolved excluded); multinomial logistic regression on 256 PCA components of
     the standardised embedding (PCA fit on the train slide). Baseline: majority class; also a random-embedding
     control with the same dimensionality. Metrics: macro-F1, balanced accuracy, per-type F1.
 (b) expression: 200 HVGs of the train slide, log1p(CP10k); ridge on the same 256 components.
     Metrics: per-gene Pearson over test cells; Pearson of cell-type means (pseudobulk).
Outputs: out/t3/{celltype_summary,celltype_per_type,expr_per_gene,expr_summary}.csv
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import glob, os, numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import f1_score, balanced_accuracy_score

B = f"{SAHA_DATA_DIR}/analysis/I_depth_benchmark"
E = f"{B}/out/he_embed"; O = f"{B}/out/t3"; os.makedirs(O, exist_ok=True)
MODELS = ["uni2_112um", "uni2_56um", "conch_112um"]

idx = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{E}/he_index_shard*of08.csv.gz"))], ignore_index=True)
emb = {m: np.concatenate([np.load(f) for f in sorted(glob.glob(f"{E}/{m}_shard*of08.npy"))]).astype(np.float32) for m in MODELS}
assert all(len(v) == len(idx) for v in emb.values()), {m: len(v) for m, v in emb.items()}
assert idx.rna_cell.is_unique
cells = pd.read_parquet(f"{B}/out/cells.parquet", columns=["slide", "ref_type"])
idx = idx.join(cells["ref_type"], on="rna_cell")
print("cells", len(idx), "| on tissue", int(idx.on_tissue.sum()), flush=True)
keep = idx.on_tissue.values
idx = idx[keep].reset_index(drop=True); emb = {m: v[keep] for m, v in emb.items()}
rng = np.random.default_rng(0)
emb["random_control"] = rng.standard_normal((len(idx), 512)).astype(np.float32)

rna = ad.read_h5ad(f"{B}/out/rna.h5ad")
rna = rna[idx.rna_cell.values]
X = rna.X.tocsr().astype(np.float32)
lib = np.asarray(X.sum(1)).ravel(); lib[lib == 0] = 1
X = sp.diags(1e4 / lib) @ X; X.data = np.log1p(X.data)
genes = np.asarray(rna.var_names)
slide = idx.slide.astype(str).values; ctype = idx.ref_type.astype(str).values


def pear_cols(P, T):
    P = P - P.mean(0); T = T - T.mean(0)
    return (P * T).sum(0) / np.sqrt((P * P).sum(0) * (T * T).sum(0) + 1e-12)


ct_rows, pt_rows, ex_rows = [], [], []
for tr, te in [("A2", "A3"), ("A3", "A2")]:
    itr, ite = slide == tr, slide == te
    Xtr = X[itr]
    m1 = np.asarray(Xtr.mean(0)).ravel(); m2 = np.asarray(Xtr.multiply(Xtr).mean(0)).ravel()
    hv = np.argsort(-(m2 - m1 ** 2))[:200]
    Ttr, Tte = X[itr][:, hv].toarray(), X[ite][:, hv].toarray()
    ltr, lte = itr & (ctype != "Unresolved"), ite & (ctype != "Unresolved")
    maj = pd.Series(ctype[ltr]).mode()[0]
    ct_rows.append(dict(fold=f"{tr}->{te}", model="majority_class", macro_f1=f1_score(ctype[lte], [maj] * lte.sum(), average="macro"),
                        balanced_acc=balanced_accuracy_score(ctype[lte], [maj] * lte.sum()), n_test=int(lte.sum())))
    for name, Z in emb.items():
        mu, sd = Z[itr].mean(0), Z[itr].std(0) + 1e-6
        pca = PCA(256, random_state=0).fit((Z[itr] - mu) / sd)
        Ptr, Pte = pca.transform((Z[itr] - mu) / sd), pca.transform((Z[ite] - mu) / sd)
        # (a) cell type
        sub = np.flatnonzero(ltr[itr])
        if len(sub) > 80000:
            sub = rng.choice(sub, 80000, replace=False)
        clf = LogisticRegression(max_iter=300, C=1.0, n_jobs=8).fit(Ptr[sub], ctype[itr][sub])
        lab_te = ctype[ite]; mask = lab_te != "Unresolved"
        pred = clf.predict(Pte[mask])
        ct_rows.append(dict(fold=f"{tr}->{te}", model=name, macro_f1=f1_score(lab_te[mask], pred, average="macro"),
                            balanced_acc=balanced_accuracy_score(lab_te[mask], pred), n_test=int(mask.sum())))
        f1s = f1_score(lab_te[mask], pred, average=None, labels=clf.classes_)
        pt_rows += [dict(fold=f"{tr}->{te}", model=name, cell_type=c, f1=f, n_test=int((lab_te[mask] == c).sum()))
                    for c, f in zip(clf.classes_, f1s)]
        # (b) expression
        rg = RidgeCV(alphas=np.logspace(0, 5, 11)).fit(Ptr, Ttr)
        Phat = rg.predict(Pte)
        r = pear_cols(Phat, Tte)
        pbm = mask
        pb_t = pd.DataFrame(Tte[pbm]).groupby(lab_te[pbm]).mean(); pb_p = pd.DataFrame(Phat[pbm]).groupby(lab_te[pbm]).mean()
        rpb = pear_cols(pb_p.values, pb_t.loc[pb_p.index].values)
        ex_rows += [dict(fold=f"{tr}->{te}", model=name, gene=genes[hv[j]], pearson=float(r[j]), pseudobulk_pearson=float(rpb[j]))
                    for j in range(len(hv))]
        print(f"{tr}->{te} {name}: macro-F1 {ct_rows[-1]['macro_f1']:.3f} | expr median r {np.nanmedian(r):.3f}", flush=True)

C = pd.DataFrame(ct_rows).round(4); C.to_csv(f"{O}/celltype_summary.csv", index=False)
pd.DataFrame(pt_rows).round(4).to_csv(f"{O}/celltype_per_type.csv", index=False)
X2 = pd.DataFrame(ex_rows); X2.to_csv(f"{O}/expr_per_gene.csv", index=False)
S = X2.groupby(["fold", "model"]).agg(median_pearson=("pearson", "median"), median_pseudobulk=("pseudobulk_pearson", "median")).round(3)
S.to_csv(f"{O}/expr_summary.csv")
print(C.to_string()); print(S.to_string())

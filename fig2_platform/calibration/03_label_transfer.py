"""Uniform CosMx -> Xenium label transfer on the 1K∩377 shared genes, per TMA/cohort group (runs on Cayuga).

usage: python 03_label_transfer.py <store_list.tsv> <shared_genes.csv> <outdir>
Reference = CosMx cells (cell_type_broad) of the same group; query = Xenium cells of the same cores.
Features: per-cell CP10k on shared genes -> log1p -> z-score per gene within each platform
(removes per-gene probe-efficiency offsets). Logistic regression (unweighted).
Writes lt_fractions.csv (per sample x core x label, both platforms) and lt_cv.csv (held-out CosMx accuracy).
"""
import sys, numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score

lst = pd.read_csv(sys.argv[1], sep="\t")
genes = pd.read_csv(sys.argv[2]).gene.tolist()
out = sys.argv[3]
GROUPS = {"APE_A9": "APE_A9", "ILE_A1": "ILE_A1", "PANC_A1": "PANC_A1",
          "IBD_A1_ileum": ["IBD_PD_A1_%d_NU01" % i for i in (1, 2, 3, 4, 5, 7)]}  # only annotated IBD stores
rng = np.random.default_rng(0)


def load(row):
    a = ad.read_zarr(row.zarr_path + "/tables/table")
    X = a.layers["raw"] if "raw" in a.layers else a.X
    X = sp.csr_matrix(X)[:, a.var_names.get_indexer(genes)].astype(np.float32)
    tot = np.asarray(X.sum(1)).ravel()
    keep = tot >= 5
    if "qc_pass" in a.obs:
        keep &= a.obs.qc_pass.astype(bool).to_numpy()
    X = X[keep]; tot = tot[keep]
    X = sp.diags(1e4 / tot) @ X
    X.data = np.log1p(X.data)
    obs = a.obs.loc[keep, ["donor_core"]].astype(str).assign(sample_id=row.sample_id)
    obs["label"] = a.obs.loc[keep, "cell_type_broad"].astype(str).to_numpy() if "cell_type_broad" in a.obs else "NA"
    return X.toarray(), obs


def zs(X):
    return (X - X.mean(0)) / (X.std(0) + 1e-6)


fr, cv = [], []
for grp, key in GROUPS.items():
    sel = lst[lst.sample_id.apply(lambda s: any(k in s for k in (key if isinstance(key, list) else [key])))]
    C = [load(r) for r in sel[sel.platform == "cosmx"].itertuples()]
    Xn = [load(r) for r in sel[sel.platform == "xenium"].itertuples()]
    Xc, oc = np.vstack([c[0] for c in C]), pd.concat([c[1] for c in C])
    Xx, ox = np.vstack([x[0] for x in Xn]), pd.concat([x[1] for x in Xn])
    Xc, Xx = zs(Xc), zs(Xx)
    ok = ~oc.label.isin(["NA", "nan"]).to_numpy()
    Xc_l, y = Xc[ok], oc.label.to_numpy()[ok]
    idx = rng.choice(len(y), min(len(y), 60000), replace=False)  # ponytail: subsample reference for speed
    tr, te = train_test_split(idx, test_size=0.2, random_state=0, stratify=y[idx])
    # unweighted: balanced class weights flattened the predicted fractions toward uniform
    clf = LogisticRegression(max_iter=300, n_jobs=4).fit(Xc_l[tr], y[tr])
    cv.append(dict(group=grp, n_ref=len(tr), n_genes=len(genes), heldout_accuracy=(clf.predict(Xc_l[te]) == y[te]).mean(),
                   heldout_balanced_accuracy=balanced_accuracy_score(y[te], clf.predict(Xc_l[te]))))
    # CosMx self-prediction too, so both platforms' fractions come from the same classifier
    oc["pred"] = clf.predict(Xc); ox["pred"] = clf.predict(Xx)
    ox["pred_conf"] = clf.predict_proba(Xx).max(1)
    for plat, o in (("cosmx", oc), ("xenium", ox)):
        for col in ("pred", "label"):
            f = o.groupby(["sample_id", "donor_core"])[col].value_counts(normalize=True).rename("fraction").reset_index()
            fr.append(f.rename(columns={col: "cell_type_broad"}).assign(group=grp, platform=plat, source=col))
    print(grp, cv[-1], flush=True)
pd.concat(fr).to_csv(f"{out}/lt_fractions.csv", index=False)
pd.DataFrame(cv).to_csv(f"{out}/lt_cv.csv", index=False)

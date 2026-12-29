"""Per-cell predictions on the held-out slide for spatial example maps (2026-11-21).

Retrains the best baseline of each task exactly as in 04/05/06/08 and saves test-slide predictions:
  T1 ridge_pc50 (1K panel -> WTx) for selected non-panel genes        -> out/pred/t1_<gene>.parquet (long)
  T2 ridge_hvg2000 + own gene for all 62 markers, measured z-scored   -> out/pred/t2.parquet (long)
  T3 UNI2-h 56 um, balanced logistic + ridge, labels + selected genes -> out/pred/t3_celltype.parquet, t3_expr.parquet
Every table carries rna_cell, slide, core_id, x_um, y_um (T3 also svs_x_ref, svs_y_ref). Prints r per saved target
so it can be checked against the metric tables.
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import glob, importlib.util, os, numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.linear_model import RidgeCV, LogisticRegression

B = f"{SAHA_DATA_DIR}/analysis/I_depth_benchmark"
O = f"{B}/out/pred"; os.makedirs(O, exist_ok=True)
T1_GENES = ["KLK2", "ACP3", "SEMG1", "MUC6", "CNN1", "DES", "HLA-DRB1", "TMPRSS2", "FBLN1", "MYLK"]
T3_GENES = ["KLK3", "KLK2", "MSMB", "AZGP1", "MYH11", "ACTA2", "SEMG1", "CD9", "TPM2", "CLU"]
FOLDS = [("A2", "A3"), ("A3", "A2")]
cells = pd.read_parquet(f"{B}/out/cells.parquet", columns=["slide", "core_id", "x_um", "y_um", "ref_type"])
rna = ad.read_h5ad(f"{B}/out/rna.h5ad")
genes_all = np.asarray(rna.var_names).astype(str)
C_all = rna.X.tocsr().astype(np.float32)


def lognorm(M):
    lib = np.asarray(M.sum(1)).ravel(); lib[lib == 0] = 1
    M = sp.diags(1e4 / lib) @ M; M = M.tocsr(); M.data = np.log1p(M.data); return M


def pear(a, b):
    a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def meta(ids):
    return cells.loc[ids, ["slide", "core_id", "x_um", "y_um", "ref_type"]].reset_index(names="rna_cell")


# ---------------- T1 (as 06_task1_panel_to_wtx.py, ridge_pc50) ----------------
ucc = set(pd.read_csv(f"{B}/../E_pros_depth/out/ucc1k_genes.txt", header=None)[0].astype(str))
ctrl = np.char.startswith(genes_all, "Neg") | np.char.startswith(genes_all, "System") | np.char.startswith(genes_all, "False")
C = C_all[:, ~ctrl]; g1 = genes_all[~ctrl]; panel = np.isin(g1, list(ucc))
Xin, Xall = lognorm(C[:, panel]), lognorm(C)
slide = rna.obs["slide"].astype(str).values; ids = np.asarray(rna.obs_names)
out = []
for tr, te in FOLDS:
    itr, ite = slide == tr, slide == te
    A = Xall[itr]; m1 = np.asarray(A.mean(0)).ravel(); m2 = np.asarray(A.multiply(A).mean(0)).ravel()
    tg = np.argsort(-np.where(panel, -np.inf, m2 - m1 ** 2))[:2000]
    keep = [j for j in tg if g1[j] in T1_GENES]
    svd = TruncatedSVD(50, random_state=0).fit(Xin[itr])
    Ztr, Zte = svd.transform(Xin[itr]), svd.transform(Xin[ite]); mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-6
    # fit on all 2,000 targets as in 06 (RidgeCV alpha is shared across targets), keep the selected genes
    rg = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit((Ztr - mu) / sd, Xall[itr][:, tg].toarray())
    P = rg.predict((Zte - mu) / sd); pos = {j: k for k, j in enumerate(tg)}
    for j in keep:
        t = Xall[ite][:, j].toarray().ravel(); p = P[:, pos[j]]
        d = meta(ids[ite]); d["gene"] = g1[j]; d["measured"] = t; d["predicted"] = p; d["fold"] = f"{tr}->{te}"; out.append(d)
        print(f"T1 {tr}->{te} {g1[j]} r={pear(p, t):.3f}", flush=True)
pd.concat(out).to_parquet(f"{O}/t1.parquet", index=False)
del Xin, Xall, C

# ---------------- T2 (as 04_task2_rna_to_protein.py, ridge_hvg2000 + own gene) ----------------
spec = importlib.util.spec_from_file_location("rp", f"{B}/../E_pros_depth/scripts/03_rna_protein.py")
rp = importlib.util.module_from_spec(spec); spec.loader.exec_module(rp)
prot = ad.read_h5ad(f"{B}/out/protein.h5ad")
prot = prot[:, (prot.var["kind"] == "target") & ~prot.var_names.isin(["Ms IgG1", "Rb IgG"])].copy()
r2 = rna[prot.obs_names]; genes = r2.var_names
X = lognorm(r2.X.tocsr().astype(np.float32))
Y = np.log1p(np.asarray(prot.X, dtype=np.float32)); ps = prot.obs["slide"].astype(str).values; pids = np.asarray(prot.obs_names)
gmap = {}
for pr in prot.var_names:
    g = rp.P2G.get(pr)
    if g is None:
        continue
    g = g if g in genes else next((a for a in rp.ALIASES.get(g, []) if a in genes), None)
    if g is not None:
        gmap[pr] = g
zs = lambda M: (M - M.mean(0)) / (M.std(0) + 1e-6)
out = []
for tr, te in FOLDS:
    itr, ite = ps == tr, ps == te
    Ytr, Yte = zs(Y[itr]), zs(Y[ite])
    m = np.asarray(X[itr].mean(0)).ravel(); m2 = np.asarray(X[itr].multiply(X[itr]).mean(0)).ravel()
    hv = np.argsort(-(m2 - m ** 2))[:2000]
    extra = [genes.get_loc(g) for g in gmap.values() if genes.get_loc(g) not in set(hv)]
    cols = np.r_[hv, extra]
    Dtr, Dte = X[itr][:, cols].toarray(), X[ite][:, cols].toarray(); mu, sd = Dtr.mean(0), Dtr.std(0) + 1e-6
    P = RidgeCV(alphas=np.logspace(0, 5, 11)).fit((Dtr - mu) / sd, Ytr).predict((Dte - mu) / sd)
    base = meta(pids[ite])
    for j, pr in enumerate(prot.var_names):
        d = base.copy(); d["marker"] = pr; d["measured"] = Yte[:, j]; d["predicted"] = P[:, j]
        d["own_gene"] = X[ite][:, genes.get_loc(gmap[pr])].toarray().ravel() if pr in gmap else np.nan
        d["fold"] = f"{tr}->{te}"; out.append(d)
        if pr in ("CD38", "EpCAM", "Beta-catenin", "CD45"):
            print(f"T2 {tr}->{te} {pr} r={pear(P[:, j], Yte[:, j]):.3f}", flush=True)
pd.concat(out).astype({"marker": "category"}).to_parquet(f"{O}/t2.parquet", index=False)
del X, Y

# ---------------- T3 (as 08_task3_controls.py, own crop, balanced) ----------------
E = f"{B}/out/he_embed"
idx = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{E}/he_index_shard*of08.csv.gz"))], ignore_index=True)
Z = np.concatenate([np.load(f) for f in sorted(glob.glob(f"{E}/uni2_56um_shard*of08.npy"))]).astype(np.float32)
keep = idx.on_tissue.values; idx = idx[keep].reset_index(drop=True); Z = Z[keep]
ct = cells.loc[idx.rna_cell, "ref_type"].astype(str).values; sl = idx.slide.astype(str).values
X = lognorm(rna[idx.rna_cell.values].X.tocsr().astype(np.float32)); gx = genes_all
rng = np.random.default_rng(0)
o1, o2 = [], []
for tr, te in FOLDS:
    itr, ite = sl == tr, sl == te
    mu, sd = Z[itr].mean(0), Z[itr].std(0) + 1e-6
    pca = PCA(256, random_state=0).fit((Z[itr] - mu) / sd)
    Ptr, Pte = pca.transform((Z[itr] - mu) / sd), pca.transform((Z[ite] - mu) / sd)
    sub = np.flatnonzero(ct[itr] != "Unresolved")
    sub = rng.choice(sub, min(80000, len(sub)), replace=False)
    clf = LogisticRegression(max_iter=500, class_weight="balanced", n_jobs=8).fit(Ptr[sub], ct[itr][sub])
    d = meta(idx.rna_cell.values[ite]); d["svs_x_ref"] = idx.svs_x_ref.values[ite]; d["svs_y_ref"] = idx.svs_y_ref.values[ite]
    d["pred_type"] = clf.predict(Pte); d["pred_prob"] = clf.predict_proba(Pte).max(1); d["fold"] = f"{tr}->{te}"; o1.append(d)
    m1 = np.asarray(X[itr].mean(0)).ravel(); m2 = np.asarray(X[itr].multiply(X[itr]).mean(0)).ravel()
    hv = np.argsort(-(m2 - m1 ** 2))[:200]
    P = RidgeCV(alphas=np.logspace(0, 5, 11)).fit(Ptr, X[itr][:, hv].toarray()).predict(Pte)
    for k, j in enumerate(hv):
        if gx[j] in T3_GENES:
            t = X[ite][:, j].toarray().ravel()
            e = d[["rna_cell", "slide", "core_id", "x_um", "y_um", "svs_x_ref", "svs_y_ref"]].copy()
            e["gene"] = gx[j]; e["measured"] = t; e["predicted"] = P[:, k]; e["fold"] = f"{tr}->{te}"; o2.append(e)
            print(f"T3 {tr}->{te} {gx[j]} r={pear(P[:, k], t):.3f}", flush=True)
pd.concat(o1).to_parquet(f"{O}/t3_celltype.parquet", index=False)
pd.concat(o2).to_parquet(f"{O}/t3_expr.parquet", index=False)
print("ok")

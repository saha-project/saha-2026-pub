"""A1/A3: re-run MaxFuse per organ (same parameters as saha-maxfuse/MaxFuse.py) at full RNA depth and after
binomial thinning of RNA counts to shallower-organ depths; save matchings, kappa and match-quality metrics.

Usage: a1_thin_maxfuse.py ORGAN OUTDIR CONV_CSV [target_median_counts ...]
Read-only on sources. Subsamples <= N cells per modality (seed 0) so runs are comparable across conditions.
RNA labels per condition:
  orig   = release Insitutype_Broad (computed at full depth) -> isolates the matching effect of depth
  pois   = supervised multinomial classifier with class profiles from full-depth cells of the organ, applied
           to the (thinned) counts -> label degradation with depth (InSituType-like, no background term)
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import sys, time, json
import h5py, numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.metrics import cohen_kappa_score
import maxfuse as mf

ORG, OUT, CONV = sys.argv[1], sys.argv[2], sys.argv[3]
TARGETS = [float(t) for t in sys.argv[4:]]
SRC = f"{SAHA_DATA_DIR}/atlas_integration"
N = 40000
rng = np.random.default_rng(0)

PRT_MAP = {"Epithelial": "Epithelial", "Endothelial": "Endothelial", "Stroma": "Stromal", "T Cells": "T",
           "B Cells": "B", "Myeloid": "Myeloid", "Dendritic Cells": "Myeloid", "Immune": "Immune-other"}
RNA_MAP = {"Epithelial": "Epithelial", "Stem": "Epithelial", "Endothelial": "Endothelial",
           "Mesenchymal-Stromal": "Stromal", "Neuronal-Glial": "Stromal", "Lymphoid-T": "T", "Lymphoid-B": "B",
           "Myeloid": "Myeloid", "Lymphoid-DC": "Myeloid", "Lymphoid-Other": "Immune-other",
           "Immune-Other": "Immune-other", "Lymphoid-Plasma": "Immune-other"}
COARSE = {"Epithelial": "Epithelial", "Endothelial": "Endothelial", "Stromal": "Stromal",
          "T": "Immune", "B": "Immune", "Myeloid": "Immune", "Immune-other": "Immune"}


def col(o, k):
    d = o[k]
    if isinstance(d, h5py.Group):
        c = d["categories"][:].astype(str); x = d["codes"][:]
        return np.where(x >= 0, c[np.clip(x, 0, None)], "nan")
    v = d[:]
    return v.astype(str) if v.dtype.kind in "OS" else v


def read_csr(g, rows):
    M = sp.csr_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=g.attrs["shape"])
    return M[rows]


def zscore(A):
    A = np.asarray(A, dtype=np.float64)
    s = A.std(0); s[s == 0] = 1
    return np.clip((A - A.mean(0)) / s, -10, 10)  # sc.pp.scale default has no clip; clip only guards outliers


# ---------------- load ----------------
fr = h5py.File(f"{SRC}/00_OrganWise_RNA_annData/adata_{ORG}.h5ad", "r")
genes = fr["var"][fr["var"].attrs["_index"]][:].astype(str)
rlab_all = col(fr["obs"], "Insitutype_Broad")
nr = len(rlab_all)
ri = np.sort(rng.choice(nr, min(N, nr), replace=False))
R = read_csr(fr["layers"]["raw"], ri).astype(np.float64)
rlab = rlab_all[ri]
# full-depth class profiles from ALL organ cells (chunked, to keep memory flat)
Rall = sp.csr_matrix((fr["layers/raw/data"][:], fr["layers/raw/indices"][:], fr["layers/raw/indptr"][:]),
                     shape=fr["layers/raw"].attrs["shape"]).astype(np.float64)
classes = np.array(sorted(set(rlab_all) - {"nan", "None", "Unknown"}))
prof = np.vstack([np.asarray(Rall[rlab_all == c].sum(0)).ravel() for c in classes]) + 0.5
logp = np.log(prof / prof.sum(1, keepdims=True))
logprior = np.log(np.array([(rlab_all == c).mean() for c in classes]))
del Rall

fp = h5py.File(f"{SRC}/00_SciMap_OrganWisePRTCellTyped_h5ad/PRT_{ORG}_SM.h5ad", "r")
markers = fp["var"][fp["var"].attrs["_index"]][:].astype(str)
pphen = col(fp["obs"], "phenotype")
np_ = len(pphen)
pi = np.sort(rng.choice(np_, min(N, np_), replace=False))
g = fp["layers"]["normalized"]
P = (read_csr(g, pi).toarray() if isinstance(g, h5py.Group) else g[:][pi]).astype(np.float64)
P = np.log1p(P)
plin = pd.Series(pphen[pi]).str.replace("likely-", "", regex=False).map(PRT_MAP).values

conv = pd.read_csv(CONV)
pairs = []
for prot, gs in conv.values:
    if prot not in markers or "Ignore" in gs:
        continue
    for gg in gs.split("/"):
        if gg in genes:
            pairs.append((gg, prot))
gidx = {x: i for i, x in enumerate(genes)}; midx = {x: i for i, x in enumerate(markers)}
rs_idx = np.array([gidx[a] for a, _ in pairs]); ps_idx = np.array([midx[b] for _, b in pairs])
Pz = zscore(P)
print(ORG, "RNA", R.shape, "PRT", P.shape, "pairs", len(pairs), flush=True)


def classify(C):
    ll = C @ logp.T + logprior
    return classes[np.asarray(ll).argmax(1)]


def kappa(a, b, coarse=False):
    a = pd.Series(a); b = pd.Series(b)
    if coarse:
        a, b = a.map(COARSE), b.map(COARSE)
    ok = a.notna() & b.notna()
    return float(cohen_kappa_score(a[ok], b[ok])), int(ok.sum())


rows = []
for tgt in [None] + TARGETS:
    t0 = time.time()
    med0 = np.median(np.asarray(R.sum(1)).ravel())
    if tgt is None or tgt >= med0:
        C = R.copy(); f = 1.0
    else:
        f = tgt / med0
        C = R.copy(); C.data = rng.binomial(C.data.astype(np.int64), f).astype(np.float64); C.eliminate_zeros()
    ncount = np.asarray(C.sum(1)).ravel(); nfeat = np.diff(C.indptr)
    lib = np.maximum(ncount, 1)
    X = sp.diags(1e4 / lib) @ C; X.data = np.log1p(X.data); X = zscore(X.toarray())
    keepg = X.std(0) > 1e-5
    fusor = mf.model.Fusor(shared_arr1=X[:, rs_idx], shared_arr2=Pz[:, ps_idx],
                           active_arr1=X[:, keepg], active_arr2=Pz[:, Pz.std(0) > 1e-5], labels1=None, labels2=None)
    fusor.split_into_batches(max_outward_size=8000, matching_ratio=4, metacell_size=2, verbose=False)
    fusor.construct_graphs(n_neighbors1=15, n_neighbors2=15, svd_components1=40, svd_components2=15,
                           resolution1=2, resolution2=2, resolution_tol=0.1, verbose=False)
    fusor.find_initial_pivots(wt1=0.3, wt2=0.3, svd_components1=25, svd_components2=20)
    fusor.refine_pivots(wt1=0.3, wt2=0.3, svd_components1=40, svd_components2=None, cca_components=25,
                        n_iters=1, randomized_svd=False, svd_runs=1, verbose=False)
    fusor.filter_bad_matches(target="pivot", filter_prop=0.5)
    fusor.propagate(svd_components1=40, svd_components2=None, wt1=0.7, wt2=0.7)
    fusor.filter_bad_matches(target="propagated", filter_prop=0.3)
    m = fusor.get_matching(order=(2, 1), target="full_data")
    mi_r, mi_p, score = np.asarray(m[0]), np.asarray(m[1]), np.asarray(m[2])
    tag = "full" if f == 1.0 else f"t{int(tgt)}"
    pd.DataFrame({"rna_i": ri[mi_r], "prt_i": pi[mi_p], "score": score}).to_parquet(f"{OUT}/match_{ORG}_{tag}.parquet")
    # one RNA match per protein cell (keep best score if duplicated)
    dfm = pd.DataFrame({"r": mi_r, "p": mi_p, "s": score}).sort_values("s", ascending=False).drop_duplicates("p")
    plab = plin[dfm.p.values]
    lab_orig = pd.Series(rlab[dfm.r.values]).map(RNA_MAP).values
    lab_pois_all = classify(C)
    lab_pois = pd.Series(lab_pois_all[dfm.r.values]).map(RNA_MAP).values
    # label-free match quality: per shared pair, r(protein, matched RNA) over matched cells vs random pairing
    Xs = X[:, rs_idx]; Ps = Pz[:, ps_idx]
    perm = rng.permutation(len(dfm))
    rr = [np.corrcoef(Ps[dfm.p.values, j], Xs[dfm.r.values, j])[0, 1] for j in range(len(pairs))]
    rn = [np.corrcoef(Ps[dfm.p.values, j], Xs[dfm.r.values[perm], j])[0, 1] for j in range(len(pairs))]
    k7o, n7 = kappa(plab, lab_orig); k4o, _ = kappa(plab, lab_orig, True)
    k7p, _ = kappa(plab, lab_pois); k4p, _ = kappa(plab, lab_pois, True)
    # classifier vs InSituType agreement on RNA cells (how far the relabel drifts from release labels)
    kc, _ = kappa(pd.Series(rlab).map(RNA_MAP).values, pd.Series(lab_pois_all).map(RNA_MAP).values)
    top_rna_frac_orig = pd.Series(lab_orig).value_counts(normalize=True).iloc[0]
    top_rna_frac_pois = pd.Series(lab_pois).value_counts(normalize=True).iloc[0]
    row = dict(organ=ORG, cond=tag, frac=f, target=tgt, med_counts=float(np.median(ncount)),
               med_genes=float(np.median(nfeat)), n_rna=len(ri), n_prt=len(pi), n_matched_prt=len(dfm),
               frac_prt_matched=len(dfm) / len(pi), med_score=float(np.median(score)),
               pair_r_median=float(np.nanmedian(rr)), pair_r_null_median=float(np.nanmedian(rn)),
               k7_orig=k7o, k4_orig=k4o, k7_pois=k7p, k4_pois=k4p, n_scored=n7,
               kappa_pois_vs_insitutype_rna=kc, top_rna_label_frac_orig=float(top_rna_frac_orig),
               top_rna_label_frac_pois=float(top_rna_frac_pois), sec=round(time.time() - t0))
    print(json.dumps(row), flush=True)
    rows.append(row)
    pd.DataFrame(rows).to_csv(f"{OUT}/a1_{ORG}.csv", index=False)
    pd.DataFrame({"pair": [f"{a}|{b}" for a, b in pairs], "r_matched": rr, "r_random": rn}).to_csv(
        f"{OUT}/a3_pairs_{ORG}_{tag}.csv", index=False)
print("done", flush=True)

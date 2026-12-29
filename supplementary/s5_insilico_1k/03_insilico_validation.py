#!/usr/bin/env python
"""K3: non-circular validation of the in-silico 1K result on PROS A2+A3 (R1 M6). Runs on Cayuga (saha env).

The 23 curated states are 19K Leiden res-2 clusters, so "recovery" by the 1K subset is partly circular (the 1K genes
helped define them). Three independent checks:
 (A) Held-out-gene reference. Non-UCC 19K genes are split at random into halves H1 and H2. Reference = Leiden on H1 only
     (no 1K gene). Test clusterings: UCC 1K (1,006 genes), three random 1K sets drawn from H2 (no overlap with H1),
     and UCC+H2 ("19K minus H1", the ceiling with no reference gene). Metrics vs the H1 reference: ARI, and oracle
     recovery (# H1 res-2 clusters with best F1 >= 0.5, every test cluster assigned to the H1 cluster it mostly holds).
     Also: does each curated state exist in H1 space (best F1 of the state vs any H1 res-2 cluster)?
 (B) Same-section protein (64-plex, matched RNA-protein cells within 3 um, E_pros_depth a3 pairs):
     (B1) protein-only Leiden clusters on matched cells -> ARI of each RNA clustering against them;
     (B2) per curated state, 5-fold logistic-regression F1 predicting the state from protein alone (vs shuffled labels),
          joined to the state's 1K recovery F1 from E_pros_depth (oracle_per_state, UCC1K res 2).
 (C) Depth: transcripts/genes per cell of the acquired CosMx 1K prostate (release SAHA_CR_PROS_A1_TAP01) vs the
     in-silico subset; acquired 1K clustered at full depth and after binomial thinning to the in-silico median
     (60 transcripts/cell): ARI thinned vs full, with a full-depth reseed as ceiling.
Same pipeline as E_pros_depth/01_insilico_1k.py: normalize_total -> log1p -> (HVG 2000 for big sets) -> scale -> PCA 50
-> kNN 15 -> Leiden (igraph). Inputs read-only. Outputs: $OUT/*.csv, summary.json
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import json, os, sys
from pathlib import Path
import anndata as ad, numpy as np, pandas as pd, scanpy as sc, scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score as ARI, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

E = Path(f"{SAHA_DATA_DIR}/analysis/E_pros_depth")
EX = f"{SAHA_DATA_DIR}/release_v2/export"
A1_1K = f"{SAHA_DATA_DIR}/release_v1/saha-v1-prostate/SAHA_CR_PROS_A1_TAP01.zarr/tables/table"
OUT = Path(os.environ.get("OUT", f"{SAHA_DATA_DIR}/analysis/K_quick/out"))
OUT.mkdir(parents=True, exist_ok=True)
sc.settings.n_jobs = 8
BAD = ("Unresolved", "background", "tiny", "Low-specificity", "Low count (median")
PART = sys.argv[1] if len(sys.argv) > 1 else "all"


def pipeline(a, genes, tag, hvg=None, seed=0, res=(1.0, 2.0)):
    x = a[:, genes].copy(); x.obs = x.obs[[]].copy()
    sc.pp.normalize_total(x, target_sum=None); sc.pp.log1p(x)
    if hvg and x.n_vars > hvg:
        sc.pp.highly_variable_genes(x, n_top_genes=hvg, flavor="seurat"); x = x[:, x.var.highly_variable].copy()
    sc.pp.scale(x, max_value=10); sc.pp.pca(x, n_comps=min(50, x.n_vars - 1), random_state=seed)
    sc.pp.neighbors(x, n_neighbors=15, random_state=seed)
    out = {}
    for r in res:
        sc.tl.leiden(x, resolution=r, key_added="l", random_state=seed, flavor="igraph", n_iterations=2, directed=False)
        out[r] = x.obs["l"].astype(str).to_numpy()
        print(f"  {tag} res {r}: {len(set(out[r]))} clusters", flush=True)
    return out


def oracle(ref, test, min_n=50):
    """per ref cluster: F1 of ref membership vs union of test clusters assigned (by majority) to it"""
    ct = pd.crosstab(test, ref)
    assign = ct.idxmax(axis=1)
    pred = pd.Series(test).map(assign).to_numpy()
    rows = []
    for c, n in pd.Series(ref).value_counts().items():
        if n < min_n:
            continue
        t, p = ref == c, pred == c
        tp = (t & p).sum()
        rows.append(dict(ref=c, n=n, f1=2 * tp / (t.sum() + p.sum()) if (t.sum() + p.sum()) else 0.0))
    return pd.DataFrame(rows)


def best_f1(ref, test):
    """per ref label: best F1 against any single test cluster"""
    ct = pd.crosstab(ref, test)
    rs, cs = ct.sum(1).to_numpy()[:, None], ct.sum(0).to_numpy()[None, :]
    f = 2 * ct.to_numpy() / (rs + cs)
    return pd.Series(f.max(1), index=ct.index)


def load_rna():
    parts = []
    for s in ["A2", "A3"]:
        a = ad.read_zarr(f"{EX}/SAHA_CosMx_PROS_{s}.zarr/tables/rna")
        a.obs_names = [f"{s}_{i}" for i in a.obs["cell"].astype(str)]
        a.obs = a.obs[[]].assign(slide=s)
        parts.append(ad.AnnData(X=sp.csr_matrix(a.X), obs=a.obs, var=a.var[["kind"]]))
    a = ad.concat(parts, merge="same")
    ref = pd.read_parquet(E / "out/a1/ref_types.parquet")
    a = a[ref.index].copy()
    a.obs = a.obs.join(ref)
    return a


summary = {}
if PART in ("all", "AB"):
    a = load_rna()
    genes19 = list(a.var_names[a.var["kind"].astype(str) == "target"])
    sys.path.insert(0, str(E / "scripts"))
    from importlib import import_module
    expand_ucc = import_module("01_insilico_1k").expand_ucc  # same probe -> gene expansion as E_pros_depth (1,006 genes)
    ucc, _ = expand_ucc([l.strip() for l in open(E / "out/ucc1k_genes.txt") if l.strip()], genes19)
    assert len(ucc) == 1006, len(ucc)
    print("cells", a.n_obs, "19K genes", len(genes19), "UCC on 19K", len(ucc), "var kinds", a.var.kind.value_counts().to_dict(), flush=True)
    rng = np.random.default_rng(42)
    rest = np.array(sorted(set(genes19) - set(ucc)))
    perm = rng.permutation(len(rest))
    H1, H2 = sorted(rest[perm[: len(rest) // 2]]), sorted(rest[perm[len(rest) // 2:]])
    summary.update(n_cells=int(a.n_obs), n_ucc=len(ucc), n_H1=len(H1), n_H2=len(H2))
    lab = {"H1_ref": pipeline(a, H1, "H1_ref", hvg=2000)}
    lab["UCC1K"] = pipeline(a, ucc, "UCC1K")
    lab["UCC+H2"] = pipeline(a, sorted(set(ucc) | set(H2)), "UCC+H2", hvg=2000)
    lab["19K_seed1"] = pipeline(a, genes19, "19K_seed1", hvg=2000, seed=1)
    for i in range(3):
        lab[f"rand1K_H2_{i}"] = pipeline(a, sorted(rng.choice(H2, len(ucc), replace=False)), f"rand1K_H2_{i}")
    L = pd.DataFrame({f"{k}_r{r}": v for k, d in lab.items() for r, v in d.items()}, index=a.obs_names)
    L.join(a.obs[["slide", "ref_type", "ref_state"]]).to_parquet(OUT / "K3_labels.parquet")

    good = ~a.obs.ref_state.astype(str).str.startswith(BAD).to_numpy()
    rows, orc = [], []
    href = L["H1_ref_r2.0"].to_numpy()
    for k in lab:
        if k == "H1_ref":
            continue
        for r in (1.0, 2.0):
            t = L[f"{k}_r{r}"].to_numpy()
            o = oracle(href, t)
            orc.append(o.assign(test=k, res=r))
            rows.append(dict(test=k, res=r, ARI_vs_H1r2=ARI(href, t), ARI_vs_H1r2_resolved=ARI(href[good], t[good]),
                             ARI_vs_H1r1=ARI(L["H1_ref_r1.0"], t), n_H1_clusters=len(o), n_H1_recovered_f1_05=int((o.f1 >= 0.5).sum()),
                             ARI_vs_curated_state=ARI(a.obs.ref_state.astype(str)[good], t[good]),
                             ARI_vs_curated_type=ARI(a.obs.ref_type.astype(str)[good], t[good])))
    pd.DataFrame(rows).to_csv(OUT / "K3A_heldout_reference.csv", index=False)
    pd.concat(orc).to_csv(OUT / "K3A_heldout_oracle_per_cluster.csv", index=False)
    st = a.obs.ref_state.astype(str)
    bf = pd.DataFrame({"best_f1_H1_r2": best_f1(st.to_numpy(), href), "best_f1_H1_r1": best_f1(st.to_numpy(), L["H1_ref_r1.0"].to_numpy()),
                       "n": st.value_counts()})
    bf.to_csv(OUT / "K3A_curated_state_in_heldout_space.csv")
    print(pd.DataFrame(rows).round(3).to_string(), flush=True); print(bf.round(2).to_string(), flush=True)

    # ---------------- (B) protein ----------------
    P_rows, M = [], []
    for s in ["A2", "A3"]:
        p = ad.read_zarr(f"{EX}/SAHA_CosMx_PROS_{s}.zarr/tables/protein")
        keep = [v for v in p.var_names if str(p.var.loc[v, "kind"]).lower() not in ("control", "negative", "neg")]
        pr = pd.read_parquet(E / f"out/a3/{s}_matched_pairs_3um.parquet")
        X = p[pr.prt_index.to_numpy(), keep].X
        X = np.log1p(np.asarray(X.todense()) if sp.issparse(X) else np.asarray(X))
        M.append(pd.DataFrame(X, index=pr.rna_cell.to_numpy(), columns=keep))
        print(s, "protein targets", len(keep), "kinds", p.var.kind.value_counts().to_dict(), "pairs", len(pr), flush=True)
    Pm = pd.concat(M)
    Pm = Pm[Pm.index.isin(a.obs_names)]
    # per-slide z-scoring removes run-level intensity offsets
    sl = pd.Series([i[:2] for i in Pm.index], index=Pm.index)
    Pz = Pm.groupby(sl).transform(lambda v: (v - v.mean()) / (v.std() + 1e-9)).clip(-10, 10)
    pa = ad.AnnData(Pz.to_numpy(np.float32), obs=pd.DataFrame(index=Pz.index))
    sc.pp.pca(pa, n_comps=30, random_state=0); sc.pp.neighbors(pa, n_neighbors=15, random_state=0)
    prot = {}
    for r in (0.5, 1.0, 2.0):
        sc.tl.leiden(pa, resolution=r, key_added="l", random_state=0, flavor="igraph", n_iterations=2, directed=False)
        prot[r] = pa.obs.l.astype(str).to_numpy(); print("protein res", r, len(set(prot[r])), flush=True)
    Lm = L.loc[Pz.index]
    goodm = ~a.obs.loc[Pz.index].ref_state.astype(str).str.startswith(BAD).to_numpy()
    for col in Lm.columns:
        for r, pl in prot.items():
            P_rows.append(dict(rna_clustering=col, protein_res=r, n_cells=len(pl), ARI=ARI(pl, Lm[col]),
                               ARI_resolved=ARI(pl[goodm], Lm[col].to_numpy()[goodm])))
    for r, pl in prot.items():
        for nm in ("ref_state", "ref_type"):
            v = a.obs.loc[Pz.index, nm].astype(str).to_numpy()
            P_rows.append(dict(rna_clustering=f"curated_{nm}", protein_res=r, n_cells=len(pl), ARI=ARI(pl, v), ARI_resolved=ARI(pl[goodm], v[goodm])))
    pd.DataFrame(P_rows).to_csv(OUT / "K3B_protein_cluster_ARI.csv", index=False)

    # (B2) per-state protein separability
    obs = a.obs.loc[Pz.index]
    m = goodm
    y = obs.ref_state.astype(str).to_numpy()[m]
    Xp = StandardScaler().fit_transform(Pz.to_numpy()[m])
    rs = np.random.default_rng(0)
    idx = rs.choice(len(y), min(len(y), 120000), replace=False)  # ponytail: subsample for speed; per-state n still >= hundreds
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    pred = cross_val_predict(clf, Xp[idx], y[idx], cv=cv, n_jobs=5)
    ysh = rs.permutation(y[idx])
    pred_sh = cross_val_predict(clf, Xp[idx], ysh, cv=cv, n_jobs=5)
    labs = sorted(set(y))
    f_true = f1_score(y[idx], pred, labels=labs, average=None)
    f_sh = f1_score(ysh, pred_sh, labels=labs, average=None)
    # same task within major type only (state vs sibling states): is the substate split protein-visible?
    tmap = obs.loc[:, ["ref_state", "ref_type"]].astype(str).drop_duplicates().set_index("ref_state").ref_type
    within = {}
    for t, sts in tmap.groupby(tmap):
        sts = [s_ for s_ in sts.index if s_ in labs]
        if len(sts) < 2:
            continue
        mm = np.isin(y[idx], sts)
        pw = cross_val_predict(clf, Xp[idx][mm], y[idx][mm], cv=cv, n_jobs=5)
        pws = cross_val_predict(clf, Xp[idx][mm], rs.permutation(y[idx][mm]), cv=cv, n_jobs=5)
        for s_, f, fs in zip(sts, f1_score(y[idx][mm], pw, labels=sts, average=None), f1_score(y[idx][mm], pws, labels=sts, average=None)):
            within[s_] = (f, fs)
    S = pd.DataFrame({"state": labs, "type": [tmap.get(l_) for l_ in labs], "n_matched": [int((y[idx] == l_).sum()) for l_ in labs],
                      "protein_f1": f_true, "protein_f1_shuffled": f_sh,
                      "protein_f1_within_type": [within.get(l_, (np.nan, np.nan))[0] for l_ in labs],
                      "protein_f1_within_type_shuffled": [within.get(l_, (np.nan, np.nan))[1] for l_ in labs]})
    S.to_csv(OUT / "K3B_state_protein_separability.csv", index=False)
    zt = Pz.join(obs.ref_state).groupby("ref_state").mean()
    zt.to_csv(OUT / "K3B_state_protein_mean_z.csv")
    print(S.round(3).to_string(), flush=True)
    summary.update(n_matched_cells=int(len(Pz)), protein_targets=int(Pz.shape[1]))
    del a

if PART == "C0":  # zarr-v3 release store needs the cosmx-spatial env (zarr 3); its scanpy is broken, so export only
    t = ad.read_zarr(A1_1K)
    sp.save_npz(OUT / "acq1k_PROS_A1_TAP01_X.npz", sp.csr_matrix(t.X))
    (OUT / "acq1k_PROS_A1_TAP01_genes.txt").write_text("\n".join(map(str, t.var_names)))
    sys.exit(0)

if PART in ("all", "C"):
    t = ad.AnnData(X=sp.load_npz(OUT / "acq1k_PROS_A1_TAP01_X.npz").astype(np.float32),
                   var=pd.DataFrame(index=(OUT / "acq1k_PROS_A1_TAP01_genes.txt").read_text().split("\n")))
    X = sp.csr_matrix(t.X)
    print("acquired 1K", t.shape, "obs cols", list(t.obs.columns)[:30], "var kinds", t.var.get("kind", pd.Series()).value_counts().to_dict() if "kind" in t.var else "-", flush=True)
    genes = [g for g in t.var_names if not str(g).lower().startswith(("neg", "systemcontrol", "falsecode"))]
    t = t[:, genes].copy(); X = sp.csr_matrix(t.X)
    if X.dtype.kind == "f" and not np.allclose(X.data[:1000], np.round(X.data[:1000])):
        raise SystemExit("acquired table X is not raw counts; check layers: %s" % list(t.layers.keys()))
    n = np.asarray(X.sum(1)).ravel(); ng = np.asarray((X > 0).sum(1)).ravel()
    keep = n >= 20
    ucc = set(open(E / "out/ucc1k_genes.txt").read().split())
    summary["acquired_1K"] = dict(n_cells=int(t.n_obs), n_cells_ge20=int(keep.sum()), n_genes=len(genes),
                                  genes_overlap_ucc_expanded=len(set(genes) & ucc),
                                  median_tx_all=float(np.median(n)), median_tx_ge20=float(np.median(n[keep])),
                                  median_genes_ge20=float(np.median(ng[keep])))
    t = t[keep].copy(); t.X = sp.csr_matrix(t.X)
    full0 = pipeline(t, list(t.var_names), "acq_full_s0", res=(0.5, 1.0, 2.0))
    full1 = pipeline(t, list(t.var_names), "acq_full_s1", seed=1, res=(0.5, 1.0, 2.0))
    target = 60.0
    p_thin = target / float(np.median(n[keep]))
    rows = []
    for rep in range(3):
        r_ = np.random.default_rng(100 + rep)
        T = t.copy(); Y = sp.csr_matrix(T.X).astype(np.int64)
        Y.data = r_.binomial(Y.data, p_thin); Y.eliminate_zeros(); T.X = Y.astype(np.float32)
        nt = np.asarray(Y.sum(1)).ravel()
        thin = pipeline(T, list(T.var_names), f"acq_thin{rep}", res=(0.5, 1.0, 2.0))
        for r in (0.5, 1.0, 2.0):
            rows.append(dict(rep=rep, res=r, p_thin=p_thin, median_tx_thinned=float(np.median(nt)),
                             ARI_thin_vs_full=ARI(full0[r], thin[r]), ARI_full_reseed=ARI(full0[r], full1[r]),
                             n_clusters_full=len(set(full0[r])), n_clusters_thin=len(set(thin[r]))))
    pd.DataFrame(rows).to_csv(OUT / "K3C_acquired1K_thinning.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(), flush=True)

json.dump(summary, open(OUT / f"K3_summary_{PART}.json", "w"), indent=1)
print(json.dumps(summary, indent=1))

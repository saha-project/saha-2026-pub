"""Per-unit spatial statistics for the cross-platform replicability analysis.

usage: python 02_spatial_stats.py P1|P2|P3
  P1  cohort 2, CosMx 6K vs Xenium 5K, 4 rectum blocks (serial sections)        [IBD_Exploration h5ads]
  P2  cohort 2, CosMx 1K vs Xenium 377, 16 blocks (adjacent sections)            [source RDS exports]
  P3  healthy reference, CosMx 1K vs Xenium 377, shared TMA cores (adjacent)     [release-store extract, out/]

Unit = one section (P1, P2) or one store x core (P3). For every unit, each platform with its own labels
harmonised to 8 lineages:
  (a) lineage neighbourhood enrichment: edges within R_NH um between lineage pairs; z and log2(obs/exp)
      against N_PERM label permutations within the unit (labelled cells only)
  (b) per-cell lineage fractions among labelled neighbours within R_NICHE um (self included) -> niches (03_)
  (d) Moran's I per shared gene, binary R_NH um weights, normality-approximation z
(c) MMP9 vs IFN-g is taken from B_ibd/tables (P1 only; MMP9 is not on the Xenium 377 panel).
Writes stats/<pair>_{nhood,moran,comp}.csv and stats/<pair>_frac.parquet.
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import sys, os, glob
import numpy as np, pandas as pd, scipy.io, scipy.sparse as sp, anndata as ad
from scipy.spatial import cKDTree
from scipy.stats import norm

R_NH, R_NICHE, N_PERM, MIN_CELLS = 30.0, 50.0, 100, 500
LIN = ["Epithelial", "Mesenchymal", "Endothelial", "Myeloid", "T/NK", "B", "Plasma", "Neuron"]
K = len(LIN)
BASE = f"{SAHA_DATA_DIR}/2025_SAHA"
HERE = f"{BASE}/Analysis/Cell_Resource_2026/D_platform/spatial_replicability"
DUL = f"{BASE}/Analysis/Cell_Resource_2026/B_ibd/cache/dulai/CosMx_1k_16"
NC = f"{BASE}/Analysis/IBD_integration/Dulai_IBD_data/NC_compare_11122025_meta.csv"
CPX = 0.1203  # CosMx um/px, as in B_ibd/scripts/01_build_cache.py
# healthy release-store cell_type_broad -> 8 lineages; Lymphoid-Other / Erythroid / nan stay unassigned
BROAD = {"Epithelial": "Epithelial", "Stem": "Epithelial", "Mesenchymal-Stromal": "Mesenchymal",
         "Endothelial": "Endothelial", "Myeloid": "Myeloid", "Lymphoid-DC": "Myeloid", "Lymphoid-T": "T/NK",
         "Lymphoid-B": "B", "Lymphoid-Plasma": "Plasma", "Neuronal-Glial": "Neuron"}


def lognorm(C):
    C = sp.csr_matrix(C, dtype=np.float32)
    tot = np.asarray(C.sum(1)).ravel(); tot[tot == 0] = 1
    C = sp.diags(1e4 / tot) @ C
    C.data = np.log1p(C.data)
    return C.tocsr()


def lab_codes(s):
    return pd.Categorical(pd.Series(s).astype(str), categories=LIN).codes.astype(int)  # -1 = unassigned


# ---------------- loaders: yield (pair_unit, platform, unit_id, xy, lab, X csr, genes) ----------------
def units_P1():
    E = f"{BASE}/Analysis/IBD_Exploration/outputs"
    for f, plat in (("cosmx_c1_spatial", "CosMx 6K"), ("xenium_c1_spatial", "Xenium 5K")):
        a = ad.read_h5ad(f"{E}/{f}.h5ad")
        blk = a.obs["block"].astype(str).str.split().str[0].to_numpy()
        for s in sorted(a.obs["sample"].unique()):
            m = (a.obs["sample"] == s).to_numpy()
            yield blk[m][0], plat, s, np.asarray(a.obsm["spatial"])[m], lab_codes(a.obs["ct_major"][m]), \
                sp.csr_matrix(a.X[m]), list(a.var_names)
        del a


def units_P2():
    nc = pd.read_csv(NC, encoding="utf-8-sig")
    blocks = nc[nc.panel == "CosMx 1K"].set_index("sample_id").block.str.replace(" ", "_")
    g1 = open(f"{DUL}/1_genes.txt").read().splitlines()  # splitlines: CosMx 1K has a gene named "MHC I"
    gx = open(f"{HERE}/cache/Xenium_MT_16/1_genes.txt").read().splitlines()
    shared = [g for g in g1 if g in set(gx)]
    for plat, d, scale in (("CosMx 1K", DUL, CPX), ("Xenium 377", f"{HERE}/cache/Xenium_MT_16", 1.0)):
        for sid in blocks.index:
            C = scipy.io.mmread(f"{d}/{sid}_counts.mtx").T.tocsr()
            genes = open(f"{d}/{sid}_genes.txt").read().splitlines()
            cells = open(f"{d}/{sid}_cells.txt").read().splitlines()
            assert C.shape == (len(cells), len(genes)), (d, sid, C.shape, len(cells), len(genes))
            m = pd.read_csv(f"{d}/{sid}_meta.csv").set_index("cell").loc[cells]
            X = lognorm(C)[:, pd.Index(genes).get_indexer(shared)]
            yield blocks[sid], plat, f"{plat}_{sid}", m[["x_raw", "y_raw"]].to_numpy(float) * scale, \
                lab_codes(m.ct_major), X, shared


def units_P3():
    fs = sorted(glob.glob(f"{HERE}/out/sp_*.parquet"))
    for f in fs:
        d = pd.read_parquet(f)
        plat = "CosMx 1K" if "_CR_" in f else "Xenium 377"
        genes = [c for c in d.columns if c not in ("sample_id", "donor_core", "x_um", "y_um", "cell_type_broad")]
        lab = lab_codes(d.cell_type_broad.map(BROAD))
        X = lognorm(d[genes].to_numpy())  # ponytail: CP10k over the shared genes only (that is all the extract carries)
        for core in sorted(d.donor_core.unique()):
            if core in ("nan", "NA", "None"):
                continue
            m = (d.donor_core == core).to_numpy()
            yield core, plat, f"{d.sample_id.iloc[0]}|{core}", d.loc[m, ["x_um", "y_um"]].to_numpy(float), lab[m], X[m], genes


# ---------------- statistics ----------------
def adjacency(xy, r):
    p = cKDTree(xy).query_pairs(r, output_type="ndarray")
    n = len(xy)
    A = sp.coo_matrix((np.ones(len(p), np.float32), (p[:, 0], p[:, 1])), shape=(n, n))
    return p, (A + A.T).tocsr()


def nhood(p, lab, rng):
    ok = (lab[p[:, 0]] >= 0) & (lab[p[:, 1]] >= 0)
    a, b = p[ok, 0], p[ok, 1]
    labelled = np.flatnonzero(lab >= 0)

    def count(L):
        x, y = L[a], L[b]
        return np.bincount(np.minimum(x, y) * K + np.maximum(x, y), minlength=K * K)

    obs = count(lab)
    perm = np.empty((N_PERM, K * K))
    L = lab.copy()
    for i in range(N_PERM):
        L[labelled] = rng.permutation(lab[labelled])
        perm[i] = count(L)
    mu, sd = perm.mean(0), perm.std(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (obs - mu) / sd
        lr = np.log2((obs + 1) / (mu + 1))
    n = np.bincount(lab[labelled], minlength=K)
    rows = []
    for i in range(K):
        for j in range(i, K):
            k = i * K + j
            rows.append(dict(l1=LIN[i], l2=LIN[j], n1=n[i], n2=n[j], obs=obs[k], exp=mu[k], z=z[k], log2oe=lr[k]))
    return rows


def niche_frac(A, lab):
    ok = lab >= 0
    H = sp.csr_matrix((np.ones(ok.sum(), np.float32), (np.flatnonzero(ok), lab[ok])), shape=(len(lab), K))
    F = np.asarray(((A + sp.eye(len(lab), dtype=np.float32, format="csr")) @ H).todense())
    tot = F.sum(1, keepdims=True)
    return (F / np.maximum(tot, 1))[ok].astype(np.float32), lab[ok]


def moran(A, X, genes):
    n = X.shape[0]
    d = np.asarray(A.sum(1)).ravel()
    S0 = d.sum(); S1 = 2 * S0; S2 = (4 * d ** 2).sum()
    E = -1 / (n - 1)
    var = (n * n * S1 - n * S2 + 3 * S0 ** 2) / ((n * n - 1) * S0 ** 2) - E ** 2
    rows = []
    for s in range(0, X.shape[1], 128):
        Z = X[:, s:s + 128].toarray().astype(np.float64)
        det = (Z > 0).mean(0)
        Z -= Z.mean(0)
        num = (Z * (A @ Z)).sum(0); den = (Z ** 2).sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            I = n / S0 * num / den
        zz = (I - E) / np.sqrt(var)
        for k, g in enumerate(genes[s:s + 128]):
            rows.append(dict(gene=g, moran_I=I[k], z=zz[k], p=2 * norm.sf(abs(zz[k])), frac_detected=det[k]))
    return rows


def main(pair):
    os.makedirs(f"{HERE}/stats", exist_ok=True)
    rng = np.random.default_rng(0)
    NH, MO, CO, FR = [], [], [], []
    for block, plat, uid, xy, lab, X, genes in {"P1": units_P1, "P2": units_P2, "P3": units_P3}[pair]():
        n_lab = int((lab >= 0).sum())
        if n_lab < MIN_CELLS:
            print(f"[skip] {uid}: {n_lab} labelled cells", flush=True); continue
        p, A = adjacency(xy, R_NH)
        _, A50 = adjacency(xy, R_NICHE)
        key = dict(pair=pair, block=block, platform=plat, unit=uid)
        NH += [dict(key, **r) for r in nhood(p, lab, rng)]
        MO += [dict(key, **r) for r in moran(A, X, genes)]
        cnt = np.bincount(lab[lab >= 0], minlength=K)
        CO += [dict(key, lineage=LIN[i], n=cnt[i], frac=cnt[i] / cnt.sum()) for i in range(K)]
        F, L = niche_frac(A50, lab)
        FR.append(pd.DataFrame(F, columns=LIN).assign(lab=L, **key))
        nn = cKDTree(xy).query(xy, k=2)[0][:, 1]
        print(f"{uid} [{block}, {plat}]: {len(lab)} cells ({n_lab} labelled), median NN {np.median(nn):.1f} um, "
              f"mean degree@{R_NH:.0f}um {2 * len(p) / len(lab):.1f}, genes {len(genes)}", flush=True)
    pd.DataFrame(NH).to_csv(f"{HERE}/stats/{pair}_nhood.csv", index=False)
    pd.DataFrame(MO).to_csv(f"{HERE}/stats/{pair}_moran.csv", index=False)
    pd.DataFrame(CO).to_csv(f"{HERE}/stats/{pair}_comp.csv", index=False)
    pd.concat(FR).to_parquet(f"{HERE}/stats/{pair}_frac.parquet", index=False)


if __name__ == "__main__":
    # self-check: Moran's I on a smooth gradient is strongly positive, on shuffled values ~0; nhood z ~0 under random labels
    r = np.random.default_rng(1)
    xy = r.uniform(0, 1000, (4000, 2))
    p, A = adjacency(xy, R_NH)
    X = sp.csr_matrix(np.column_stack([xy[:, 0] / 1000 + 0.01, r.permutation(xy[:, 0] / 1000) + 0.01]))
    mo = moran(A, X, ["grad", "shuf"])
    assert mo[0]["moran_I"] > 0.8 and abs(mo[1]["moran_I"]) < 0.05, mo
    z = np.array([x["z"] for x in nhood(p, r.integers(0, K, 4000), r)])
    assert np.nanmax(np.abs(z)) < 5, z
    main(sys.argv[1])

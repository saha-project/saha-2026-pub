"""B1-B4: confound tests for 'H&E morphology tracks local composition' (Fig 4E/F, S7; referee 1 M7, referee 2 minor 10).
Inputs: G_conch/mapped/<slide>.{tiles,cells}.parquet and G_conch fov_*_props_primary.csv (same FOV tables as Fig 4E/F).
B1 block-level holdout CCA (train on 2 blocks, test on the 3rd; no sister sections in training)
B2 spatial-block permutation null (contiguous FOV chunks along a Hilbert path, and circular shifts along it)
B3 registration offset 0-250 um at FOV level (Fig 4F statistic) and at tile level (cells under each tile)
B4 coarse layer (RNA-neighbourhood k-means, k=4) regressed out / stratified
Usage: b_he_confounds.py   (paths resolved relative to this file)
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import pearsonr
from sklearn.cluster import KMeans
from statsmodels.stats.multitest import multipletests

AN = Path(SAHA_DATA_DIR, "analysis")
G = AN / "G_conch"; MAP = G / "mapped"; OUT = AN / "L_confounds/outputs"
rng = np.random.default_rng(0)
SL = ["SAHA_HE_APE_A9_SJ01", "SAHA_HE_APE_A9_TAP03", "SAHA_HE_ILE_A1_SJ01", "SAHA_HE_ILE_A1_TAP03",
      "SAHA_HE_COL_A1_EC02", "SAHA_HE_COL_A1_SJ01", "SAHA_HE_COL_A1_TAP01"]
BLOCK = {s: s.split("_")[2] for s in SL}  # APE / ILE / COL
LIN = ["Stem", "Endothelial", "Myeloid", "Lymphoid-B", "Lymphoid-T", "Lymphoid-DC", "Lymphoid-Other",
       "Mesenchymal-Stromal", "Neuronal-Glial", "Erythroid", "Epithelial", "Lymphoid-Plasma"]
HALF = 256 * 0.2628 / 2  # half tile side, um
NP = int(sys.argv[1]) if len(sys.argv) > 1 else 1000

X = pd.read_csv(G / "fov_morphotype_props_primary.csv", index_col=[0, 1]); X.columns = X.columns.astype(int)
Y = pd.read_csv(G / "fov_lineage_props_primary.csv", index_col=[0, 1])[LIN]
slides = X.index.get_level_values(0).values
T = {s: pd.read_parquet(MAP / f"{s}.tiles.parquet") for s in SL}
C = {s: pd.read_parquet(MAP / f"{s}.cells.parquet") for s in SL}
res = {}


# ---------------- shared helpers ----------------
def clr(P, eps=1e-3):
    L = np.log(np.asarray(P) + eps); return L - L.mean(1, keepdims=True)


def cca(A, B, reg=1e-2):  # identical to G_conch 03_fov_analysis.cca
    A = A - A.mean(0); B = B - B.mean(0); n = len(A)
    Sxx = A.T @ A / n; Syy = B.T @ B / n; Sxy = A.T @ B / n
    Sxx += reg * np.trace(Sxx) / len(Sxx) * np.eye(len(Sxx)); Syy += reg * np.trace(Syy) / len(Syy) * np.eye(len(Syy))
    ix = np.linalg.inv(np.linalg.cholesky(Sxx)).T; iy = np.linalg.inv(np.linalg.cholesky(Syy)).T
    U, s, Vt = np.linalg.svd(ix.T @ Sxy @ iy)
    return s, ix @ U, iy @ Vt.T


def coupling(Xs, Ys):
    """Fig 4F statistic: mean over lineages of the best |Spearman| with any morphotype across FOVs."""
    xr = Xs.rank().values; yr = Ys.rank().values
    xr = (xr - xr.mean(0)); yr = (yr - yr.mean(0))
    nx = np.linalg.norm(xr, axis=0); ny = np.linalg.norm(yr, axis=0)
    R = (yr.T @ xr) / np.outer(ny, nx)
    ok = ny > 0
    return float(np.nanmax(np.abs(R[ok]), 1).mean())


def within_slide_center(D):
    return D.groupby(level=0).transform(lambda v: v - v.mean())


def fov_centres(s):
    c = C[s]; b = c.groupby("fov").agg(x0=("x_um", "min"), x1=("x_um", "max"), y0=("y_um", "min"), y1=("y_um", "max"))
    return pd.DataFrame({"x": (b.x0 + b.x1) / 2, "y": (b.y0 + b.y1) / 2})


def hilbert_d(n, x, y):
    d = 0; s = n // 2
    while s > 0:
        rx = int((x & s) > 0); ry = int((y & s) > 0)
        d += s * s * ((3 * rx) ^ ry)
        if ry == 0:
            if rx == 1:
                x, y = s - 1 - x, s - 1 - y
            x, y = y, x
        s //= 2
    return d


ORDER = {}  # per slide: FOV ids in Hilbert order (only FOVs used in Fig 4E/F)
for s in SL:
    used = X.loc[s].index.values
    ce = fov_centres(s).loc[used]
    q = ((ce - ce.min()) / (ce.max() - ce.min()).max() * 63).round().astype(int)
    ORDER[s] = used[np.argsort([hilbert_d(64, a, b) for a, b in zip(q.x, q.y)])]


def perm_rows(s, kind, chunk=5):
    o = ORDER[s]; n = len(o)
    if kind == "fov":
        return dict(zip(o, rng.permutation(o)))
    if kind == "shift":   # circular shift along the Hilbert path, at least one chunk away
        k = rng.integers(chunk, n - chunk + 1); return dict(zip(o, np.roll(o, k)))
    ch = [o[i:i + chunk] for i in range(0, n, chunk)]
    perm = np.concatenate([ch[i] for i in rng.permutation(len(ch))])
    return dict(zip(o, perm))   # chunks keep their internal adjacency


def permute_Y(kind):
    parts = []
    for s in SL:
        m = perm_rows(s, kind); ys = Y.loc[s]
        parts.append(pd.DataFrame(ys.loc[[m[f] for f in ys.index]].values, index=pd.MultiIndex.from_product([[s], ys.index]), columns=LIN))
    return pd.concat(parts)


def pooled_within_r(Xd, Yd):
    """Within-slide (rank, slide-centred) Pearson grid, as in G_conch spearman_perFOV_withinslide."""
    xr = within_slide_center(Xd.groupby(level=0).rank()).values; yr = within_slide_center(Yd.groupby(level=0).rank()).values
    R = (yr.T @ xr) / np.outer(np.linalg.norm(yr, axis=0) + 1e-12, np.linalg.norm(xr, axis=0) + 1e-12)
    return R  # lineages x morphotypes


# ---------------- B2 spatial-block permutation null ----------------
obs_coup = {s: coupling(X.loc[s], Y.loc[s]) for s in SL}
obs_cca = cca(clr(X.values), clr(Y.values))[0][:3]
obs_R = pooled_within_r(X, Y)
null = {k: {"coup": {s: [] for s in SL}, "cca": [], "R": []} for k in ["fov", "chunk", "shift"]}
for kind in null:
    for i in range(NP):
        Yp = permute_Y(kind)
        for s in SL:
            null[kind]["coup"][s].append(coupling(X.loc[s], Yp.loc[s]))
        null[kind]["cca"].append(cca(clr(X.values), clr(Yp.values))[0][:3])
        null[kind]["R"].append(pooled_within_r(X, Yp))
b2 = []
for kind in null:
    for s in SL:
        nl = np.array(null[kind]["coup"][s])
        b2.append(dict(null=kind, slide=s, observed=obs_coup[s], null_lo=np.percentile(nl, 2.5), null_hi=np.percentile(nl, 97.5),
                       P=(1 + (nl >= obs_coup[s]).sum()) / (1 + NP)))
    nc = np.array(null[kind]["cca"])
    for j in range(3):
        b2.append(dict(null=kind, slide="pooled CCA CC%d" % (j + 1), observed=obs_cca[j], null_lo=np.percentile(nc[:, j], 2.5),
                       null_hi=np.percentile(nc[:, j], 97.5), P=(1 + (nc[:, j] >= obs_cca[j]).sum()) / (1 + NP)))
b2 = pd.DataFrame(b2)
b2["q_BH_slides"] = np.nan
for kind in null:
    m = (b2.null == kind) & b2.slide.isin(SL)
    b2.loc[m, "q_BH_slides"] = multipletests(b2.loc[m, "P"], method="fdr_bh")[1]
b2.to_csv(OUT / "b2_spatial_block_null.csv", index=False)
# per-pair empirical P under each null -> BH -> count of q < 0.05 (of 216)
pairs = []
for kind in null:
    NR = np.abs(np.array(null[kind]["R"]))
    P = (1 + (NR >= np.abs(obs_R)[None]).sum(0)) / (1 + NP)
    ok = ~np.isnan(obs_R)
    q = np.full(P.shape, np.nan); q[ok] = multipletests(P[ok], method="fdr_bh")[1]
    res[f"b2_pairs_q<0.05_{kind}"] = int((q < 0.05).sum())
    for (li, l) in enumerate(LIN):
        for (mi, mm) in enumerate(X.columns):
            pairs.append(dict(null=kind, lineage=l, morphotype=f"M{mm}", r_within=obs_R[li, mi], P=P[li, mi], q=q[li, mi]))
pairs = pd.DataFrame(pairs); pairs.to_csv(OUT / "b2_pair_pvalues.csv", index=False)
key = [("Lymphoid-Plasma", "M5"), ("Mesenchymal-Stromal", "M5"), ("Lymphoid-Plasma", "M8"), ("Mesenchymal-Stromal", "M1"), ("Mesenchymal-Stromal", "M2")]
res["b2_key_pairs"] = pairs.set_index(["lineage", "morphotype"]).loc[key].reset_index().round(4).to_dict("records")
print(b2.round(3).to_string()); print({k: v for k, v in res.items() if k.startswith("b2_pairs")}, flush=True)


# ---------------- B1 block-level holdout ----------------
blocks = np.array([BLOCK[s] for s in slides])
Xc, Yc = clr(X.values), clr(Y.values)


def holdout(Xc, Yc, by, k=3):
    rows = []
    for b in np.unique(by):
        tr, te = by != b, by == b
        _, A, B = cca(Xc[tr], Yc[tr]); mx, my = Xc[tr].mean(0), Yc[tr].mean(0)
        u, v = (Xc[te] - mx) @ A[:, :k], (Yc[te] - my) @ B[:, :k]
        for s in np.unique(slides[te]):
            ii = slides[te] == s
            rows.append(dict(held_out=b, slide=s, **{f"cc{i+1}": pearsonr(u[ii, i], v[ii, i])[0] for i in range(k)}))
    return pd.DataFrame(rows)


b1 = holdout(Xc, Yc, blocks).assign(scheme="leave-one-block-out")
b1s = holdout(Xc, Yc, slides).assign(scheme="leave-one-section-out (published)")
# null: chunk-permuted Y (spatial-block null), same holdout
nb1 = []
for i in range(min(NP, 500)):
    Yp = clr(permute_Y("chunk").values)
    nb1.append(holdout(Xc, Yp, blocks)[["cc1", "cc2", "cc3"]].values)
nb1 = np.array(nb1)  # perm x section x cc
obs = b1[["cc1", "cc2", "cc3"]].values
b1["P_cc1_chunknull"] = (1 + (nb1[:, :, 0] >= obs[None, :, 0]).sum(0)) / (1 + len(nb1))
b1["null_cc1_hi"] = np.percentile(nb1[:, :, 0], 97.5, axis=0)
# replication of the within-slide morphotype x lineage grid: training blocks vs held-out block
rep = []
for b in np.unique(blocks):
    trs = [s for s in SL if BLOCK[s] != b]; tes = [s for s in SL if BLOCK[s] == b]
    Rtr = pooled_within_r(X.loc[trs], Y.loc[trs]).ravel()
    for s in tes:
        Rte = pooled_within_r(X.loc[[s]], Y.loc[[s]]).ravel(); ok = ~np.isnan(Rtr) & ~np.isnan(Rte)
        rep.append(dict(held_out=b, slide=s, grid_r=pearsonr(Rtr[ok], Rte[ok])[0], sign_agree=float((np.sign(Rtr[ok]) == np.sign(Rte[ok])).mean())))
b1 = b1.merge(pd.DataFrame(rep), on=["held_out", "slide"])
pd.concat([b1, b1s]).to_csv(OUT / "b1_block_holdout.csv", index=False)
print(pd.concat([b1, b1s]).round(3).to_string(), flush=True)


# ---------------- B3 registration offset ----------------
def fov_props_shift(s, dx, dy):
    """Same FOV assignment as G_conch fov_tables, with tiles displaced by (dx, dy)."""
    t = T[s].copy(); t["x_um"] += dx; t["y_um"] += dy
    c = C[s]; box = c.groupby("fov").agg(x0=("x_um", "min"), x1=("x_um", "max"), y0=("y_um", "min"), y1=("y_um", "max"))
    ctr = np.c_[(box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2]
    _, j = cKDTree(ctr).query(t[["x_um", "y_um"]].values); b = box.iloc[j]
    inside = (t.x_um.values >= b.x0.values) & (t.x_um.values <= b.x1.values) & (t.y_um.values >= b.y0.values) & (t.y_um.values <= b.y1.values)
    t = t[inside].assign(fov=box.index.values[j][inside])
    M = pd.crosstab(t.fov, t.leiden).reindex(columns=range(18), fill_value=0)
    R = pd.crosstab(c.fov, c.lineage).reindex(columns=LIN, fill_value=0)
    keep = M.index[M.sum(1) >= 10].intersection(R.index[R.sum(1) >= 100])
    return M.loc[keep].div(M.loc[keep].sum(1), 0), R.loc[keep].div(R.loc[keep].sum(1), 0)


SHIFTS = [0, 12.5, 25, 50, 100, 250, 1000]
DIRS = range(0, 360, 45)
b3 = []
for s in SL:
    for d in SHIFTS:
        v = [coupling(*fov_props_shift(s, d * np.cos(np.radians(a)), d * np.sin(np.radians(a)))) for a in (DIRS if d else [0])]
        b3.append(dict(level="FOV", slide=s, shift_um=d, stat=np.mean(v)))

# tile level: lineage composition of the cells under each tile footprint (square, half side 33.6 um)
trees = {s: {l: cKDTree(C[s].loc[C[s].lineage == l, ["x_um", "y_um"]].values) for l in LIN if (C[s].lineage == l).sum()} for s in SL}
allc = {s: cKDTree(C[s][["x_um", "y_um"]].values) for s in SL}


def tile_comp(s, dx=0., dy=0., min_cells=5):
    t = T[s]; q = t[["x_um", "y_um"]].values + [dx, dy]
    n = allc[s].query_ball_point(q, HALF, p=np.inf, return_length=True)
    keep = n >= min_cells
    F = np.zeros((keep.sum(), len(LIN)))
    for i, l in enumerate(LIN):
        if l in trees[s]:
            F[:, i] = trees[s][l].query_ball_point(q[keep], HALF, p=np.inf, return_length=True)
    F = F / np.maximum(F.sum(1, keepdims=True), 1)
    return t.leiden.values[keep], F, keep


def eta2(lab, F, cov=None):
    """Mean over lineages of the variance in tile lineage fraction explained by morphotype (one-way R^2);
    with cov (one-hot layer), partial R^2 of morphotype beyond the layer."""
    M = pd.get_dummies(lab).values.astype(float)
    def ssr(D):
        D1 = np.c_[np.ones(len(F)), D]; beta, *_ = np.linalg.lstsq(D1, F, rcond=None); return ((F - D1 @ beta) ** 2).sum(0)
    sst = ((F - F.mean(0)) ** 2).sum(0)
    if cov is None:
        r2 = 1 - ssr(M) / np.where(sst > 0, sst, np.nan)
    else:
        s0 = ssr(cov); r2 = 1 - ssr(np.c_[cov, M]) / np.where(s0 > 0, s0, np.nan)
    w = F.mean(0) >= 0.01  # lineages with >= 1% of cells
    return float(np.nanmean(r2[w]))


for s in SL:
    # ideal-label reference: an 18-class label made from the tile's own RNA composition at 0 um (perfectly
    # position-specific by construction); its decay with shift is the most any tile label could show at this grain
    lab0, F0, keep0 = tile_comp(s)
    ideal = KMeans(18, n_init=4, random_state=0).fit_predict(F0)
    for d in SHIFTS:
        v, vi = [], []
        for a in (DIRS if d else [0]):
            dx, dy = d * np.cos(np.radians(a)), d * np.sin(np.radians(a))
            lab, F, keep = tile_comp(s, dx, dy)
            v.append(eta2(lab, F))
            # ideal label follows the tile; composition taken at the shifted window (tiles kept in both)
            both = keep & keep0; m0 = both[keep0]; m1 = both[keep]
            vi.append(eta2(ideal[m0], F[m1]))
        b3.append(dict(level="tile", slide=s, shift_um=d, stat=np.mean(v)))
        b3.append(dict(level="tile_ideal_RNA_label", slide=s, shift_um=d, stat=np.mean(vi)))
b3 = pd.DataFrame(b3); b3.to_csv(OUT / "b3_offset.csv", index=False)
print(b3.pivot_table(index=["level", "slide"], columns="shift_um", values="stat").round(4).to_string(), flush=True)


# ---------------- B4 coarse layer ----------------
# layer = k-means (k=4, pooled over slides) of each cell's 100-um neighbourhood lineage composition (RNA only, no H&E)
nb = []
for s in SL:
    c = C[s]; xy = c[["x_um", "y_um"]].values
    sub = rng.choice(len(c), min(len(c), 20000), replace=False)
    F = np.zeros((len(c), len(LIN)))
    for i, l in enumerate(LIN):
        if l in trees[s]:
            F[:, i] = trees[s][l].query_ball_point(xy, 100, return_length=True)
    F = F / np.maximum(F.sum(1, keepdims=True), 1)
    C[s]["_F"] = list(F); nb.append(F[sub])
km = KMeans(4, n_init=10, random_state=0).fit(np.vstack(nb))
cent = pd.DataFrame(km.cluster_centers_, columns=LIN)
names = {}
for k, r in cent.iterrows():
    top = r.sort_values(ascending=False).index[:2]
    names[k] = f"L{k}:" + "+".join(t.replace("Lymphoid-", "").replace("Mesenchymal-", "") for t in top)
for s in SL:
    C[s]["layer"] = km.predict(np.vstack(C[s]["_F"].values)); C[s].drop(columns="_F", inplace=True)
res["b4_layers"] = {names[k]: cent.loc[k].round(3)[cent.loc[k] > 0.05].to_dict() for k in cent.index}
res["b4_layer_frac_cells"] = pd.concat([C[s].layer for s in SL]).map(names).value_counts(normalize=True).round(3).to_dict()

# FOV level: regress layer fractions (+ slide) out of CLR morphotype and CLR lineage, then coupling / CCA on residuals
L = pd.concat([pd.crosstab(C[s].fov, C[s].layer).reindex(columns=range(4), fill_value=0).pipe(lambda d: d.div(d.sum(1), 0))
               .set_axis(pd.MultiIndex.from_product([[s], pd.crosstab(C[s].fov, C[s].layer).index]), axis=0) for s in SL])
L = L.loc[X.index]
D = np.c_[pd.get_dummies(slides).values.astype(float), L.values[:, :3]]


def resid(A, D):
    beta, *_ = np.linalg.lstsq(D, A, rcond=None); return A - D @ beta


Xr = resid(clr(X.values), D); Yr = resid(clr(Y.values), D)
Xr_df = pd.DataFrame(Xr, index=X.index, columns=X.columns); Yr_df = pd.DataFrame(Yr, index=Y.index, columns=LIN)
b4 = []
for s in SL:
    b4.append(dict(analysis="FOV coupling, CLR, slide-only adjusted", slide=s,
                   value=coupling(pd.DataFrame(resid(clr(X.loc[s].values), np.ones((len(X.loc[s]), 1)))), pd.DataFrame(resid(clr(Y.loc[s].values), np.ones((len(X.loc[s]), 1)))))))
    obs_adj = coupling(Xr_df.loc[s], Yr_df.loc[s])
    ys = Yr_df.loc[s]; nl_s = []
    for i in range(NP):
        mm_ = perm_rows(s, "chunk"); nl_s.append(coupling(Xr_df.loc[s], pd.DataFrame(ys.loc[[mm_[f] for f in ys.index]].values)))
    b4.append(dict(analysis="FOV coupling, CLR, layer-adjusted", slide=s, value=obs_adj))
    b4.append(dict(analysis="FOV coupling, layer-adjusted, chunk-null 97.5%", slide=s, value=np.percentile(nl_s, 97.5)))
    b4.append(dict(analysis="FOV coupling, layer-adjusted, chunk-null P", slide=s, value=(1 + (np.array(nl_s) >= obs_adj).sum()) / (1 + NP)))
s_raw = cca(clr(X.values) - 0, clr(Y.values))[0][:3]
s_adj = cca(Xr, Yr)[0][:3]
# spatial-block null for the layer-adjusted CCA (permute residual Y in FOV chunks)
nl = []
for i in range(min(NP, 500)):
    parts = []
    for s in SL:
        m = perm_rows(s, "chunk"); ys = Yr_df.loc[s]; parts.append(ys.loc[[m[f] for f in ys.index]].values)
    nl.append(cca(Xr, np.vstack(parts))[0][:3])
nl = np.array(nl)
res["b4_cca_raw_cc1_3"] = s_raw.round(3).tolist(); res["b4_cca_layer_adj_cc1_3"] = s_adj.round(3).tolist()
res["b4_cca_layer_adj_chunknull_hi97.5"] = np.percentile(nl, 97.5, axis=0).round(3).tolist()
res["b4_cca_layer_adj_P"] = [float((1 + (nl[:, j] >= s_adj[j]).sum()) / (1 + len(nl))) for j in range(3)]
# key pairs after layer adjustment (within-slide Pearson on residuals)
for l, mm in key:
    r_raw = pearsonr(within_slide_center(pd.DataFrame(clr(X.values), index=X.index, columns=X.columns))[int(mm[1:])],
                     within_slide_center(pd.DataFrame(clr(Y.values), index=Y.index, columns=LIN))[l])[0]
    b4.append(dict(analysis=f"pair {mm}~{l}: within-slide r (CLR)", slide="pooled", value=r_raw))
    b4.append(dict(analysis=f"pair {mm}~{l}: layer-adjusted r (CLR)", slide="pooled", value=pearsonr(Xr_df[int(mm[1:])], Yr_df[l])[0]))

# tile level: partial R^2 of morphotype beyond the tile's layer (majority layer of its cells), plus shift control
lay_tree = {s: {k: cKDTree(C[s].loc[C[s].layer == k, ["x_um", "y_um"]].values) for k in range(4) if (C[s].layer == k).sum()} for s in SL}
for s in SL:
    for d in [0, 25, 50, 100, 1000]:
        v_raw, v_adj = [], []
        for a in (DIRS if d else [0]):
            dx, dy = d * np.cos(np.radians(a)), d * np.sin(np.radians(a))
            lab, F, keep = tile_comp(s, dx, dy)
            q = T[s][["x_um", "y_um"]].values[keep] + [dx, dy]
            Lc = np.c_[[lay_tree[s][k].query_ball_point(q, HALF, p=np.inf, return_length=True) if k in lay_tree[s] else np.zeros(len(q)) for k in range(4)]].T
            lay = Lc.argmax(1); Ld = pd.get_dummies(lay).values.astype(float)[:, 1:]
            v_raw.append(eta2(lab, F)); v_adj.append(eta2(lab, F, cov=Ld))
        b4.append(dict(analysis=f"tile R2 morphotype, shift {d} um", slide=s, value=np.mean(v_raw)))
        b4.append(dict(analysis=f"tile partial R2 beyond layer, shift {d} um", slide=s, value=np.mean(v_adj)))
    # within the epithelial-mucosa layer only
b4 = pd.DataFrame(b4); b4.to_csv(OUT / "b4_layer.csv", index=False)
print(json.dumps(res, indent=1, default=float)); print(b4.round(4).to_string())
json.dump(res, open(OUT / "b_summary.json", "w"), indent=1, default=float)

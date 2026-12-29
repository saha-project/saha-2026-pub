"""Screens along the cross-platform epithelial inflammation axis. PRE-STATED (rules written before running).

Predictor = the epithelium-intrinsic score (UP_EPI composite, control-adjusted; 03_epithelial.py / epi_composites.csv)
measured on ONE platform; outcome measured on the OTHER platform's serial section of the same block, so density,
segmentation and spillover artefacts cannot be shared between predictor and outcome.
  S377 (CXCL2 CXCL6 DMBT1 CFB SERPINB3)                         -> outcomes on CosMx 1K   (direction '377->1K')
  S1K  (LCN2 REG1A CXCL5 CXCL8 SAA1/2 DMBT1 CEACAM6 OLFM4)      -> outcomes on Xenium 377 (direction '1K->377')
Units: the 16 cohort 2 blocks; score and outcome both tissue-centred (minus tissue mean over the blocks used); Spearman.
Under every null below, the two scores are permuted JOINTLY across blocks within tissue (they are correlated, rho 0.83).

Label quality (reported, not used for selection): per platform and lineage, in-type vs out-of-type detection of one
marker (EPCAM, PDGFRB, PECAM1, CD68, MZB1, CD3E, MS4A1), as in disease_replication; for fine states, the cross-platform
agreement of the state's within-lineage CLR across the 16 blocks (a state measured consistently on both platforms).

1. Lineage-resolved gene screen. Lineages (ct_major): Epithelial, Mesenchymal (fibroblast/stromal), Endothelial,
   Myeloid, Plasma, T/NK. Per block x lineage pseudobulk of raw counts (blocks with >= 30 cells of the lineage),
   logCPM = log2(1e6 * count / lineage total + 1). Outcome genes: every gene of the outcome panel (CosMx 1K 950, Xenium
   377) detected in >= 1% of the lineage's cells, minus the union of both score gene sets and control/negative probes.
   Spearman rho (t-approximation P); BH over genes within lineage x direction.
   Specificity: 20 detection-matched control genes per gene (nearest log10 detection within lineage, same panel);
   spec = rho - median control rho.
   HIT RULE: q < 0.05 AND rho beyond all 20 controls' rho on its side (above max if rho > 0, below min if rho < 0) AND,
   if the gene (same lineage) is also testable on the other panel, the same sign in the reverse direction.
   Null for the number of hits: 1,000 joint within-tissue permutations of the scores, full rule re-applied; report
   expected hits and P(perm hits >= observed), per lineage x direction and in total.
   Directional check (descriptive): the 4 rectum blocks on CosMx 6K / Xenium 5K (07_00 export), 5K score -> gene on 6K
   and 6K score -> gene on 5K in the same lineage, sign of Spearman over 4 blocks, where the gene exists.
2. Cell-state composition: fine states (ct_minor) with >= 200 cells on BOTH platforms; CLR (pseudocount 0.5) within
   lineage over those states. Rule as in 05: same sign in both cross-platform directions and BH q < 0.05 in at least
   one (BH within lineage x direction).
3. Spatial: per block, for Plasma, Myeloid, Mesenchymal, Endothelial, T/NK cells: median distance to the nearest
   epithelial cell. PRIMARY = relative distance = that median / median for all non-epithelial cells of the block (controls
   for epithelial density); raw median (log) reported. Crypt proxy: the same relative distance to the nearest
   transient-amplifying epithelial cell (stem-cell labels: 16 cells on 1K, 107 on 377 -> crypt base not derivable).
   Rule as in 2, BH within outcome family (to-epithelium 5, to-TA 5) x direction.
A null result is acceptable and will be reported as such.
Outputs (axis_screen/): label_quality.csv, gene_screen.csv, gene_hits.csv, gene_null.csv, state_screen.csv,
spatial_screen.csv, block_pb.parquet
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import os, glob
import numpy as np, pandas as pd, scipy.io, scipy.sparse as sp
from scipy import stats
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
IB = os.path.dirname(HERE)
ROOT = f"{SAHA_DATA_DIR}/2025_SAHA"
CR = f"{ROOT}/Analysis/Cell_Resource_2026"
SRC = {"1K": (f"{CR}/B_ibd/cache/dulai/CosMx_1k_16", "CosMx 1K", 0.1203),
       "377": (f"{CR}/D_platform/spatial_replicability/cache/Xenium_MT_16", "Xenium 377 MT", 1.0)}
NC = pd.read_csv(f"{ROOT}/Analysis/IBD_integration/Dulai_IBD_data/NC_compare_11122025_meta.csv", encoding="utf-8-sig")
LIN = ["Epithelial", "Mesenchymal", "Endothelial", "Myeloid", "Plasma", "T/NK"]
SCORE_GENES = set("LCN2 REG1A CXCL5 CXCL8 SAA1/2 DMBT1 CEACAM6 OLFM4 CXCL2 CXCL6 CFB SERPINB3".split())
MARK = {"Epithelial": "EPCAM", "Mesenchymal": "PDGFRB", "Endothelial": "PECAM1", "Myeloid": "CD68", "Plasma": "MZB1",
        "T/NK": "CD3E", "B": "MS4A1"}
MIN_CELLS, NCTRL, NPERM, DET_MIN = 30, 20, 1000, 0.01
rng = np.random.default_rng(7)

# ---------------- load: per block x lineage pseudobulk, fine-state counts, spatial distances ----------------
PB, ST, SPT, LQ = [], [], [], []
for plat, (folder, pname, scale) in SRC.items():
    nc = NC[NC.panel == pname].set_index("sample_id")
    for f in sorted(glob.glob(f"{folder}/*_counts.mtx")):
        sid = int(os.path.basename(f).split("_")[0]); d = f[:-len("_counts.mtx")]
        C = scipy.io.mmread(f).T.tocsr()
        genes = np.array(open(f"{d}_genes.txt").read().splitlines()); cells = open(f"{d}_cells.txt").read().splitlines()
        assert C.shape == (len(cells), len(genes))
        m = pd.read_csv(f"{d}_meta.csv").set_index("cell").loc[cells]
        r = nc.loc[sid]; unit = r.block.split()[0] + "_" + r.tissue_type
        maj, mnr = m.ct_major.astype(str).to_numpy(), m.ct_minor.astype(str).to_numpy()
        for l in LIN:
            k = maj == l
            if k.sum() == 0:
                continue
            E = C[k]
            PB.append(pd.DataFrame(dict(platform=plat, unit=unit, lineage=l, gene=genes, sum=np.asarray(E.sum(0)).ravel(),
                                        ndet=np.asarray((E > 0).sum(0)).ravel(), ncell=int(k.sum()))))
        for l, g in MARK.items():  # label quality counts
            if g in genes:
                det = np.asarray((C[:, np.flatnonzero(genes == g)[0]] > 0).todense()).ravel()
                LQ.append(dict(platform=plat, unit=unit, lineage=l, marker=g, n_in=int((maj == l).sum()),
                               det_in=int(det[maj == l].sum()), n_out=int((maj != l).sum()), det_out=int(det[maj != l].sum())))
        ST.append(pd.DataFrame({"platform": plat, "unit": unit, "lineage": maj, "state": mnr}).value_counts().rename("n").reset_index())
        xy = m[["x_raw", "y_raw"]].to_numpy(float) * scale
        epi, ta = maj == "Epithelial", (maj == "Epithelial") & (mnr == "Transient amplifying")
        de = cKDTree(xy[epi]).query(xy)[0] if epi.any() else np.full(len(xy), np.nan)
        dt = cKDTree(xy[ta]).query(xy)[0] if ta.any() else np.full(len(xy), np.nan)
        non = ~epi
        for l in ["Plasma", "Myeloid", "Mesenchymal", "Endothelial", "T/NK"]:
            k = maj == l
            if k.sum() < MIN_CELLS:
                continue
            for tgt, dd in (("epithelium", de), ("TA", dt)):
                SPT.append(dict(platform=plat, unit=unit, lineage=l, target=tgt, median_um=np.median(dd[k]),
                                rel=np.median(dd[k]) / np.median(dd[non])))
        print(plat, sid, unit, C.shape, flush=True)
PB = pd.concat(PB, ignore_index=True); PB.to_parquet(f"{HERE}/block_pb.parquet", index=False)
ST = pd.concat(ST, ignore_index=True); SPT = pd.DataFrame(SPT)
LQ = pd.DataFrame(LQ).groupby(["platform", "lineage", "marker"], as_index=False)[["n_in", "det_in", "n_out", "det_out"]].sum()
LQ["ratio"] = (LQ.det_in / LQ.n_in) / (LQ.det_out / LQ.n_out)

# ---------------- scores ----------------
EC = pd.read_csv(f"{IB}/epi_composites.csv")
EC = EC[(EC.set == "all") & (EC.gene == "[UP_EPI]")]
S = pd.DataFrame({"1K": EC[(EC.dataset == "C2_CosMx1K") & (EC.scope == "1K")].set_index("unit").adj,
                  "377": EC[(EC.dataset == "C2_Xenium377") & (EC.scope == "377")].set_index("unit").adj})
TIS = pd.Series({u: u.split("_")[1] for u in S.index})
UNITS = S.index.to_numpy()
# joint within-tissue permutations of block labels (applied to both scores together)
PERMS = []
for _ in range(NPERM):
    p = UNITS.copy()
    for t in ("Ileum", "Rectum"):
        ix = np.flatnonzero(TIS[UNITS].to_numpy() == t); p[ix] = rng.permutation(UNITS[ix])
    PERMS.append(dict(zip(UNITS, p)))
OTHER = {"1K": "377", "377": "1K"}  # outcome platform -> predictor score platform


def centre(v, units):
    v = pd.Series(v, index=units); return (v - v.groupby(TIS[units].to_numpy()).transform("mean")).to_numpy()


def zrank(Y):
    R = np.apply_along_axis(stats.rankdata, 0, Y)
    return (R - R.mean(0)) / np.where(R.std(0) > 0, R.std(0), np.nan)


def spearman_mat(x, RY):
    """x: (n,), RY: standardised ranks (n, g) -> rho (g,), p (g,)"""
    rx = stats.rankdata(x); rx = (rx - rx.mean()) / rx.std()
    rho = (rx[:, None] * RY).mean(0)
    n = len(x); t = rho * np.sqrt((n - 2) / np.maximum(1 - rho ** 2, 1e-12))
    return rho, 2 * stats.t.sf(np.abs(t), n - 2)


def bh(p):
    out = np.full(len(p), np.nan); ok = ~np.isnan(p)
    if ok.any():
        out[ok] = stats.false_discovery_control(p[ok], method="bh")
    return out


# ---------------- 1. gene screen ----------------
MATS = {}  # (platform, lineage) -> (units, genes, centred logCPM matrix, detection, control index lists)
for (plat, l), s in PB.groupby(["platform", "lineage"]):
    nc_ = s.drop_duplicates("unit").set_index("unit").ncell
    units = [u for u in UNITS if nc_.get(u, 0) >= MIN_CELLS]
    s = s[s.unit.isin(units)]
    W = s.pivot(index="unit", columns="gene", values="sum").loc[units]
    det = s.groupby("gene").ndet.sum() / nc_[units].sum()
    keep = det[(det >= DET_MIN) & ~det.index.isin(SCORE_GENES) &
               ~det.index.str.contains(r"^(?:Neg|NEG|System|BLANK|Blank|Unassigned|antisense|Deprecated|Intergenic)")].index
    L = np.log2(1e6 * W[keep].div(W.sum(1), axis=0) + 1)
    X = np.column_stack([centre(L[g].to_numpy(), units) for g in keep])
    lg = np.log10(det[keep].to_numpy())
    ctrl = [np.argsort(np.abs(lg - lg[i]) + np.where(np.arange(len(lg)) == i, np.inf, 0))[:NCTRL] for i in range(len(lg))]
    MATS[(plat, l)] = (units, np.array(keep), zrank(X), det[keep].to_numpy(), np.array(ctrl))


def screen_one(plat, l, perm=None):
    units, genes, X, det, ctrl = MATS[(plat, l)]
    sp_ = OTHER[plat]
    sc = S[sp_].loc[[perm[u] for u in units] if perm else units].to_numpy()
    rho, p = spearman_mat(centre(sc, units), X)
    cr = rho[ctrl]
    beyond = np.where(rho > 0, rho > np.nanmax(cr, 1), rho < np.nanmin(cr, 1))
    return genes, rho, p, bh(p), beyond, np.nanmedian(cr, 1), det


def run_screen(perm=None):
    res = {}
    for key in MATS:
        res[key] = screen_one(*key, perm=perm)
    hits = {}
    for (plat, l), (genes, rho, p, q, beyond, cmed, det) in res.items():
        rev = res.get((OTHER[plat], l))
        revmap = dict(zip(rev[0], rev[1])) if rev else {}
        rr = np.array([revmap.get(g, np.nan) for g in genes])
        same = np.isnan(rr) | (np.sign(rr) == np.sign(rho))
        hits[(plat, l)] = (q < 0.05) & beyond & same
    return res, hits


res, hits = run_screen()
rows = []
for (plat, l), (genes, rho, p, q, beyond, cmed, det) in res.items():
    rev = res.get((OTHER[plat], l)); revmap = dict(zip(rev[0], zip(rev[1], rev[3]))) if rev else {}
    for i, g in enumerate(genes):
        rr = revmap.get(g, (np.nan, np.nan))
        rows.append(dict(direction=f"{OTHER[plat]}->{plat}", lineage=l, gene=g, n_blocks=len(MATS[(plat, l)][0]), det=det[i],
                         rho=rho[i], p=p[i], q=q[i], ctrl_rho_median=cmed[i], spec=rho[i] - cmed[i], beyond_ctrl=beyond[i],
                         rev_rho=rr[0], rev_q=rr[1], hit=hits[(plat, l)][i]))
G = pd.DataFrame(rows)
G.to_csv(f"{HERE}/gene_screen.csv", index=False)

obs_hits = {k: int(v.sum()) for k, v in hits.items()}
null = {k: [] for k in MATS}
for i, perm in enumerate(PERMS):
    _, h = run_screen(perm)
    for k in MATS:
        null[k].append(int(h[k].sum()))
nrows = [dict(direction=f"{OTHER[p]}->{p}", lineage=l, n_genes=len(MATS[(p, l)][1]), n_blocks=len(MATS[(p, l)][0]),
              obs_hits=obs_hits[(p, l)], null_mean=np.mean(null[(p, l)]), null_95=np.quantile(null[(p, l)], 0.95),
              p_perm=(1 + np.sum(np.array(null[(p, l)]) >= obs_hits[(p, l)])) / (NPERM + 1)) for (p, l) in MATS]
tot_null = np.sum([null[k] for k in MATS], axis=0)
nrows.append(dict(direction="all", lineage="all", n_genes=sum(len(v[1]) for v in MATS.values()), n_blocks=16,
                  obs_hits=sum(obs_hits.values()), null_mean=tot_null.mean(), null_95=np.quantile(tot_null, 0.95),
                  p_perm=(1 + np.sum(tot_null >= sum(obs_hits.values()))) / (NPERM + 1)))
N = pd.DataFrame(nrows); N.to_csv(f"{HERE}/gene_null.csv", index=False)

# directional check on 6K/5K (4 rectum blocks)
H = G[G.hit].copy()
pb6 = os.path.join(HERE, "pb_6k5k.csv.gz")
if os.path.exists(pb6) and len(H):
    q6 = pd.read_csv(pb6)
    q6["plat"] = q6.panel.map({"CosMx_6k_4": "6K", "Xenium_5K_4": "5K"})
    q6 = q6[q6.ncell >= MIN_CELLS]
    q6["lcpm"] = np.log2(1e6 * q6["sum"] / q6.groupby(["plat", "sample_id", "lineage"])["sum"].transform("sum") + 1)
    s65 = EC[EC.dataset.isin(["C2_CosMx6K", "C2_Xenium5K"]) & EC.scope.isin(["6K", "5K"])]
    sc = {p: s65[s65.scope == p].assign(sid=lambda d: d.unit) for p in ("6K", "5K")}
    nc4 = NC[NC.panel.isin(["CosMx 6k", "Xenium 5K"])]
    sid2unit = {(("6K" if r.panel == "CosMx 6k" else "5K"), r.sample_id): r.block.split()[0] + "_" + r.tissue_type for r in nc4.itertuples()}
    q6["unit"] = [sid2unit[(p, s)] for p, s in zip(q6.plat, q6.sample_id)]
    chk = []
    for r in H.itertuples():
        for op, sp_ in (("6K", "5K"), ("5K", "6K")):
            y = q6[(q6.plat == op) & (q6.lineage == r.lineage) & (q6.gene == r.gene)].set_index("unit").lcpm
            x = sc[sp_].set_index("unit").adj
            u = y.index.intersection(x.index)
            chk.append(stats.spearmanr(x[u], y[u]).statistic if len(u) >= 3 and y[u].nunique() > 1 else np.nan)
        H.loc[r.Index, "rho_5Kscore->6K"], H.loc[r.Index, "rho_6Kscore->5K"] = chk[-2], chk[-1]
H.to_csv(f"{HERE}/gene_hits.csv", index=False)

# ---------------- 2. cell-state composition ----------------
tot = ST.groupby(["platform", "lineage", "state"]).n.sum().unstack(0).fillna(0)
ok = tot[(tot["1K"] >= 200) & (tot["377"] >= 200)].reset_index()
srows = []
CLR = {}
for plat in ("1K", "377"):
    s = ST[ST.platform == plat].merge(ok[["lineage", "state"]], on=["lineage", "state"])
    W = s.pivot_table(index="unit", columns=["lineage", "state"], values="n", aggfunc="sum").reindex(UNITS).fillna(0)
    for l in W.columns.get_level_values(0).unique():
        if W[l].shape[1] < 2:
            continue
        Lg = np.log(W[l] + 0.5); CLR[(plat, l)] = Lg.sub(Lg.mean(1), axis=0)
for (plat, l), M in CLR.items():
    sp_ = OTHER[plat]
    for st in M.columns:
        y = centre(M[st].to_numpy(), UNITS); x = centre(S[sp_].loc[UNITS].to_numpy(), UNITS)
        r = stats.spearmanr(x, y)
        same = CLR.get((sp_, l))
        agree = stats.spearmanr(centre(M[st].to_numpy(), UNITS), centre(same[st].to_numpy(), UNITS)).statistic if same is not None and st in same else np.nan
        srows.append(dict(direction=f"{sp_}->{plat}", lineage=l, state=st, rho=r.statistic, p=r.pvalue, xplat_agreement=agree))
SS = pd.DataFrame(srows)
SS["q"] = SS.groupby(["direction", "lineage"]).p.transform(lambda v: bh(v.to_numpy()))
piv = SS.pivot_table(index=["lineage", "state"], columns="direction", values=["rho", "q"])
SS["replicates"] = SS.apply(lambda r: (np.sign(piv.loc[(r.lineage, r.state), "rho"]).nunique() == 1) and
                            (piv.loc[(r.lineage, r.state), "q"] < 0.05).any(), axis=1)
SS.to_csv(f"{HERE}/state_screen.csv", index=False)

# ---------------- 3. spatial ----------------
prow = []
for (plat, l, tgt), s in SPT.groupby(["platform", "lineage", "target"]):
    s = s.set_index("unit").reindex(UNITS).dropna()
    u = s.index.to_numpy()
    for metric, v in (("rel", s.rel), ("log_median_um", np.log(s.median_um))):
        r = stats.spearmanr(centre(S[OTHER[plat]].loc[u].to_numpy(), u), centre(v.to_numpy(), u))
        prow.append(dict(direction=f"{OTHER[plat]}->{plat}", target=tgt, lineage=l, metric=metric, n=len(u), rho=r.statistic, p=r.pvalue))
P = pd.DataFrame(prow)
P["q"] = P.groupby(["direction", "target", "metric"]).p.transform(lambda v: bh(v.to_numpy()))
pp = P.pivot_table(index=["target", "lineage", "metric"], columns="direction", values=["rho", "q"])
P["replicates"] = P.apply(lambda r: (np.sign(pp.loc[(r.target, r.lineage, r.metric), "rho"]).nunique() == 1) and
                          (pp.loc[(r.target, r.lineage, r.metric), "q"] < 0.05).any(), axis=1)
P.to_csv(f"{HERE}/spatial_screen.csv", index=False)
LQ.to_csv(f"{HERE}/label_quality.csv", index=False)

# ---------------- print ----------------
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300); pd.set_option("display.max_columns", 30)
print("\nLABEL QUALITY (in/out marker ratio)\n" + LQ.pivot_table(index="lineage", columns="platform", values="ratio").round(2).to_string())
print("\nGENE SCREEN: hits vs permutation null\n" + N.round(3).to_string(index=False))
print("\nmin q per lineage x direction:\n" + G.groupby(["direction", "lineage"]).q.min().round(3).to_string())
print("\nHITS\n" + (H.round(3).to_string(index=False) if len(H) else "none"))
print("\nTop 5 per lineage x direction by p (for context):")
print(G.sort_values("p").groupby(["direction", "lineage"]).head(5).sort_values(["direction", "lineage", "p"])[
    ["direction", "lineage", "gene", "det", "rho", "q", "spec", "beyond_ctrl", "rev_rho"]].round(3).to_string(index=False))
print("\nCELL STATES\n" + SS.sort_values(["lineage", "state", "direction"]).round(3).to_string(index=False))
print("\nSPATIAL\n" + P.sort_values(["target", "metric", "lineage", "direction"]).round(3).to_string(index=False))

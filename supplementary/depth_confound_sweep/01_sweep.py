"""Depth / detection-rate confound sweep for score- and detection-based claims (Fig 5E, 5F, 5G; egress/CXCR4 text).
Local data only: Data/preprocessed/h5ad/RNA/SAHA_{APE,ILE,COL,LN}_RNA.h5ad (raw layer, nCount_RNA) and
Data/preprocessed/adata_combined_appendix_lymph_node.h5ad + Analysis/Cross-organ/outputs/gc_obs_assignments.csv.
Definitions are those of C_gc/cayuga/02_gi_egress_isotype_cayuga.py and C_gc/scripts/01_gc_composition_isotype.py
(units = SAHA_Sample x SAHA_batchcode with >= 2,000 cells; PC_label = Insitutype_Labelled contains 'plasma' and not
'plasmacytoid'; GALT niches from the 20-NN mean of normalized CCL19+CCL21+CXCL13, top 10% = interior, 60-90% = edge).

Tests (rules fixed before running):
 T1 Fig 5F  per-cell binomial thinning of gut plasma cells to the pooled LN plasma-cell median nCount (cells already
            below it untouched); recompute IgA1-/IgG1-dominant fractions; donors as units; exact two-sided MWU LN vs
            each gut organ. 10 thinning replicates averaged.
 T2 Fig 5E  pure-IgG fraction of IgG/IgA+ GALT-interior cells after per-cell thinning of every gut cell to a common
            depth (the smallest of the three organs' median nCount among those cells); donors; MWU, BH over 3 pairs.
 T3 egress  per unit, interior minus LP-distal mean among IGH+ cells of: the original score (z CXCR4 - z CXCR5 -
            z GPR183), CXCR4 alone, log nCount, and 10 detection-matched control genes (shared gut-panel genes, immune /
            chemokine / Ig genes excluded, closest to CXCR4 in detection among pooled gut IGH+ cells). Does CXCR4 exceed
            its controls (Wilcoxon on units), and do controls reproduce the APE > ILE > COL ordering (donor MWU APE vs COL)?
 T4 Fig 5G  focus GCs (LN-GC4, APE-GC2): (i) published median-ratio thinning reproduced; (ii) per-cell quantile depth
            matching (each APE cell thinned to the LN depth at its depth rank within cell type); (iii) every gene with
            5-95% detection: LN - APE(matched) detection difference; percentile of each isotype in that distribution;
            (iv) spillover: isotype detection in GC B cells with vs without a plasma cell within 15 um.
Outputs (this folder): t1_pc_dominance_thinned.csv, t2_pure_igg_thinned.csv, t3_egress_controls.csv,
t3_egress_tests.csv, t4_gc_isotype.csv, t4_spillover.csv, reproduction_check.csv
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import os, re
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from scipy import stats
from sklearn.neighbors import NearestNeighbors
from scipy.spatial import cKDTree

ROOT = f"{SAHA_DATA_DIR}/2025_SAHA"
HERE = os.path.dirname(os.path.abspath(__file__))
ISO = ["IGHA1", "IGHG1", "IGHG2", "IGHM", "IGHD"]
NICHE_G = ["CCL19", "CCL21", "CXCL13"]
SC = ["CXCR4", "CXCR5", "GPR183"]
IMMUNE = re.compile(r"^(IG[HKL]|JCHAIN|MZB1|CXCL|CCL|CCR|CXCR|XCL|IL\d|IL[0-9A-Z]|TNF|HLA-|CD\d|MS4A|PTPRC|LTB|"
                    r"GPR183|S1PR|KLF2|SELL|CD69|FCER|FCGR|LYZ|S100A|TRB|TRA|TRD|TRG|GZM|PRF1|NKG7|IRF|BCL|AICDA|"
                    r"PAX5|POU2AF1|SPIB|BLK|BANK1|VPREB|TCL1|RGS1|RGS13|MKI67|TOP2A|PRDM1|XBP1|TNFRSF|Neg|System)", re.I)
rng = np.random.default_rng(0)


def stack(X, n=50_000):
    return sp.vstack([sp.csr_matrix(X[i:i + n]) for i in range(0, X.shape[0], n)]).tocsr()


def mwu(a, b):
    a, b = pd.Series(a).dropna(), pd.Series(b).dropna()
    if len(a) < 2 or len(b) < 2:
        return np.nan
    return stats.mannwhitneyu(a, b, alternative="two-sided", method="exact").pvalue


def dom_frac(M):
    """M: cells x 5 isotype counts -> dominant-isotype fractions among IGH+ cells (idxmax = first max, as original)."""
    pos = M.sum(1) > 0
    if not pos.any():
        return {f"dom_{g}": np.nan for g in ISO}
    d = np.argmax(M[pos], 1)
    return {f"dom_{g}": float((d == i).mean()) for i, g in enumerate(ISO)}


def thin(M, p):
    return rng.binomial(M.astype(int), np.clip(p, 0, 1)[:, None] if np.ndim(p) else p)


# ------------------------------------------------------------------ organ pass
organs = {}
for org in ["APE", "ILE", "COL", "LN"]:
    a = ad.read_h5ad(f"{ROOT}/Data/preprocessed/h5ad/RNA/SAHA_{org}_RNA.h5ad", backed="r")
    obs = a.obs[["SAHA_Sample", "SAHA_batchcode", "Insitutype_Labelled", "nCount_RNA", "CenterX_global_px", "CenterY_global_px"]
                + (["qcCellsFlagged"] if org == "LN" else [])].copy()
    R = stack(a.layers["raw"]); var = pd.Index(a.var_names)
    Nn = stack(a.layers["normalized"]) if org != "LN" else None
    a.file.close()
    if org == "LN":  # the Cayuga LN atlas object (used for Fig 5F) holds release-QC-passing cells only; gut objects are unfiltered
        keep = ~obs.qcCellsFlagged.astype(str).str.lower().isin(["true", "1"]).to_numpy() if "qcCellsFlagged" in obs else None
    organs[org] = dict(obs=obs.reset_index(drop=True), R=R, var=var, N=Nn)
    if org == "LN":
        organs[org] = dict(obs=obs[keep].reset_index(drop=True), R=R[keep], var=var, N=None)
    print(org, R.shape, flush=True)

col = lambda o, g, layer="R": np.asarray(organs[o][layer][:, organs[o]["var"].get_loc(g)].todense()).ravel()
pcmask = lambda o: (organs[o]["obs"].Insitutype_Labelled.astype(str).str.contains("plasma", case=False) &
                    ~organs[o]["obs"].Insitutype_Labelled.astype(str).str.contains("plasmacytoid", case=False)).to_numpy()


def units(o):
    ob = organs[o]["obs"]
    for (s, b), idx in ob.groupby(["SAHA_Sample", "SAHA_batchcode"], observed=True).groups.items():
        idx = np.asarray(idx)
        if len(idx) >= 2000:
            xy = ob.loc[idx, ["CenterX_global_px", "CenterY_global_px"]].to_numpy(float)
            ok = np.isfinite(xy).all(1)
            yield str(s), str(b), idx[ok], xy[ok]


# ---------------- T1: Fig 5F plasma-cell dominance, thinned ----------------
iso = {o: np.column_stack([col(o, g) for g in ISO]) for o in organs}
lib = {o: organs[o]["obs"].nCount_RNA.to_numpy(float) for o in organs}
target = np.median(lib["LN"][pcmask("LN")])
rep_rows, t1 = [], []
ref = pd.read_csv(f"{ROOT}/Analysis/Cell_Resource_2026/C_gc/cayuga/out/pc_isotype_per_unit.csv")
for o in organs:
    pc = pcmask(o)
    for s, b, idx, _ in units(o):
        m = idx[pc[idx]]
        M = iso[o][m]
        obsd = dom_frac(M)
        r = ref[(ref.organ == o) & (ref.unit_id == f"{s}__{b}") & (ref["mask"] == "PC_label")]
        rep_rows.append(dict(check="T1 dom_IGHA1 vs cayuga", unit=f"{s}__{b}", local=obsd["dom_IGHA1"],
                             cayuga=r.dom_IGHA1.iloc[0] if len(r) else np.nan, n_local=len(m), n_cayuga=r.n.iloc[0] if len(r) else np.nan))
        if o == "LN":
            th = obsd
        else:
            reps = [dom_frac(thin(M, np.minimum(1, target / np.maximum(lib[o][m], 1)))) for _ in range(10)]
            th = pd.DataFrame(reps).mean().to_dict()
        t1.append(dict(organ=o, sample=s, batch=b, n_pc=len(m), median_lib=np.median(lib[o][m]),
                       **{f"obs_{k}": v for k, v in obsd.items()}, **{f"thin_{k}": v for k, v in th.items()}))
t1 = pd.DataFrame(t1)
don = t1.groupby(["organ", "sample"]).mean(numeric_only=True).reset_index()
t1_tests = []
for metric in ("dom_IGHA1", "dom_IGHG1"):
    for v in ("obs", "thin"):
        for g in ("APE", "ILE", "COL"):
            a_, b_ = don[don.organ == "LN"][f"{v}_{metric}"], don[don.organ == g][f"{v}_{metric}"]
            t1_tests.append(dict(metric=metric, version=v, comparison=f"LN vs {g}", LN_mean=a_.mean(), gut_mean=b_.mean(),
                                 n=f"{len(a_)} vs {len(b_)}", p=mwu(a_, b_)))
t1_tests = pd.DataFrame(t1_tests)
t1_tests.to_csv(f"{HERE}/t1_pc_dominance_thinned.csv", index=False)
print(f"T1 target depth (LN PC median nCount) = {target:.0f}")
print(t1_tests.round(4).to_string(index=False))

# ---------------- T2 + T3: GALT niches ----------------
shared = sorted(set(organs["APE"]["var"]) & set(organs["ILE"]["var"]) & set(organs["COL"]["var"]))
cand = [g for g in shared if not IMMUNE.match(g) and g not in ISO + NICHE_G + SC]
igh_all, det = {}, []
for o in ("APE", "ILE", "COL"):
    igh_all[o] = iso[o][:, :5].sum(1) > 0
ci = {o: organs[o]["var"].get_indexer(cand) for o in ("APE", "ILE", "COL")}
dpool = sum(np.asarray((organs[o]["R"][igh_all[o]][:, ci[o]] > 0).sum(0)).ravel() for o in ci) / sum(igh_all[o].sum() for o in ci)
d_cx = sum((col(o, "CXCR4")[igh_all[o]] > 0).sum() for o in ci) / sum(igh_all[o].sum() for o in ci)
ctrl = [cand[i] for i in np.argsort(np.abs(np.log2(np.maximum(dpool, 1e-6) / d_cx)))[:10]]
print(f"T3 CXCR4 detection among gut IGH+ cells {d_cx:.3f}; controls: {ctrl} "
      f"(det {[round(float(dpool[cand.index(g)]), 3) for g in ctrl]})")
z = lambda x: (x - x.mean()) / x.std() if x.std() > 0 else np.zeros_like(x)
t2, t3 = [], []
for o in ("APE", "ILE", "COL"):
    gpos_all = (iso[o][:, 1] > 0) | (iso[o][:, 2] > 0)
    for s, b, idx, xy in units(o):
        Nm = {g: col(o, g, "N")[idx] for g in NICHE_G + SC + ctrl}
        chemo = sum(Nm[g] for g in NICHE_G)
        _, nb = NearestNeighbors(n_neighbors=21).fit(xy).kneighbors(xy)
        cs = chemo[nb[:, 1:]].mean(1)
        q6, q9 = np.quantile(cs, [.6, .9])
        niche = np.where(cs >= q9, "interior", np.where(cs >= q6, "edge", "distal"))
        M = iso[o][idx]
        igh = M.sum(1) > 0
        if igh.sum() < 30:
            continue
        # T2 pure IgG among IgG/IgA+ interior cells
        sel = (niche == "interior") & ((M[:, 1] > 0) | (M[:, 2] > 0) | (M[:, 0] > 0))
        if sel.sum() >= 10:
            gp, ap = (M[sel, 1] > 0) | (M[sel, 2] > 0), M[sel, 0] > 0
            t2.append(dict(organ=o, sample=s, batch=b, n=int(sel.sum()), median_lib=np.median(lib[o][idx][sel]),
                           obs_pure_igg=float((gp & ~ap).mean()), Mcells=M[sel], libs=lib[o][idx][sel]))
        # T3 egress deltas among IGH+ cells (z over all cells of the unit, as original)
        zs = {g: z(Nm[g]) for g in SC + ctrl}
        scores = {"original": zs["CXCR4"] - zs["CXCR5"] - zs["GPR183"], "CXCR4_only": zs["CXCR4"],
                  "log_nCount": np.log1p(lib[o][idx])}
        scores.update({f"ctrl_{g}": zs[g] for g in ctrl})
        scores.update({f"origCtrl_{g}": zs[g] - zs["CXCR5"] - zs["GPR183"] for g in ctrl})
        row = dict(organ=o, sample=s, batch=b, n_igh_interior=int((igh & (niche == "interior")).sum()))
        for k, v in scores.items():
            row[k] = v[igh & (niche == "interior")].mean() - v[igh & (niche == "distal")].mean()
        t3.append(row)
        print("  ", o, s, b, flush=True)
# T2 thinning to a common depth
t2 = pd.DataFrame(t2)
T2 = min(np.median(np.concatenate(t2[t2.organ == o].libs.tolist())) for o in ("APE", "ILE", "COL"))
th = []
for r in t2.itertuples():
    vals = []
    for _ in range(10):
        Mt = thin(r.Mcells, np.minimum(1, T2 / np.maximum(r.libs, 1)))
        keep = Mt[:, :3].sum(1) > 0
        gp, ap = (Mt[keep, 1] > 0) | (Mt[keep, 2] > 0), Mt[keep, 0] > 0
        vals.append(float((gp & ~ap).mean()) if keep.sum() >= 10 else np.nan)
    th.append(np.nanmean(vals))
t2["thin_pure_igg"] = th
t2 = t2.drop(columns=["Mcells", "libs"])
d2 = t2.groupby(["organ", "sample"]).mean(numeric_only=True).reset_index()
t2t = []
for v in ("obs_pure_igg", "thin_pure_igg"):
    ps = []
    for a_, b_ in (("APE", "ILE"), ("APE", "COL"), ("ILE", "COL")):
        x, y = d2[d2.organ == a_][v], d2[d2.organ == b_][v]
        ps.append(dict(version=v, comparison=f"{a_} vs {b_}", med_a=x.median(), med_b=y.median(), n=f"{len(x)} vs {len(y)}", p=mwu(x, y)))
    q = stats.false_discovery_control([p["p"] for p in ps])
    t2t += [dict(p_, q=qq) for p_, qq in zip(ps, q)]
t2t = pd.DataFrame(t2t)
t2.to_csv(f"{HERE}/t2_pure_igg_per_unit.csv", index=False); t2t.to_csv(f"{HERE}/t2_pure_igg_thinned.csv", index=False)
print(f"T2 common depth = {T2:.0f}"); print(t2t.round(4).to_string(index=False))
# T3 tests
t3 = pd.DataFrame(t3); t3.to_csv(f"{HERE}/t3_egress_controls.csv", index=False)
t3["ctrl_median"] = t3[[f"ctrl_{g}" for g in ctrl]].median(1)
t3["origCtrl_median"] = t3[[f"origCtrl_{g}" for g in ctrl]].median(1)
d3 = t3.groupby(["organ", "sample"]).mean(numeric_only=True).reset_index()
t3t = []
for o in ("APE", "ILE", "COL"):
    u = t3[t3.organ == o]
    for a_, b_ in (("CXCR4_only", "ctrl_median"), ("original", "origCtrl_median")):
        d = u[a_] - u[b_]
        t3t.append(dict(test=f"{a_} - {b_} (units, Wilcoxon)", organ=o, n=len(d), med_a=u[a_].median(), med_b=u[b_].median(),
                        n_pos=int((d > 0).sum()), p=stats.wilcoxon(d).pvalue))
for k in ["original", "CXCR4_only", "ctrl_median", "origCtrl_median", "log_nCount"]:
    t3t.append(dict(test=f"APE vs COL donor MWU: {k}", organ="APE vs COL", n=f"{(d3.organ == 'APE').sum()} vs {(d3.organ == 'COL').sum()}",
                    med_a=d3[d3.organ == "APE"][k].median(), med_b=d3[d3.organ == "COL"][k].median(),
                    p=mwu(d3[d3.organ == "APE"][k], d3[d3.organ == "COL"][k])))
    t3t.append(dict(test=f"donor medians APE/ILE/COL: {k}", organ="all",
                    med_a="/".join(f"{d3[d3.organ == o][k].median():.3f}" for o in ("APE", "ILE", "COL"))))
t3t = pd.DataFrame(t3t); t3t.to_csv(f"{HERE}/t3_egress_tests.csv", index=False)
print(t3t.to_string(index=False))

# ---------------- T4: Fig 5G focus GCs ----------------
a = ad.read_h5ad(f"{ROOT}/Data/preprocessed/adata_combined_appendix_lymph_node.h5ad")
gc = pd.read_csv(f"{ROOT}/Analysis/Cross-organ/outputs/gc_obs_assignments.csv", index_col=0)
gc.index = gc.index.astype(str); assert (gc.index == a.obs_names).all()
R = a.layers["raw"]; R = R.tocsr() if sp.issparse(R) else sp.csr_matrix(R)
tot = np.asarray(R.sum(1)).ravel()
org = a.obs["SAHA_organcode"].astype(str).to_numpy(); ct = a.obs["cell_types_insitutype"].astype(str).to_numpy()
gid = gc.gc_id.astype(str).to_numpy()
xy = a.obs[["CenterX_global_px", "CenterY_global_px"]].to_numpy(float) * 0.1203
var = list(a.var_names)
FOC = {"LN": gid == "LN-GC4", "APE": gid == "APE-GC2"}
t4, sp_rows = [], []
for ctl in ("all_types", "PC", "GCBC", "NBC/MBC"):
    mL = FOC["LN"] & ((ct == ctl) if ctl != "all_types" else True)
    mA = FOC["APE"] & ((ct == ctl) if ctl != "all_types" else True)
    RL, RA = R[mL].toarray(), R[mA].toarray()
    p_med = np.median(tot[FOC["LN"]]) / np.median(tot[FOC["APE"]])  # published: focus-GC medians
    # (ii) per-cell quantile matching within cell type
    rk = stats.rankdata(tot[mA]) / (mA.sum() + 1)
    tgt = np.quantile(tot[mL], rk)
    p_cell = np.minimum(1, tgt / np.maximum(tot[mA], 1))
    detL = (RL > 0).mean(0)
    detA = (RA > 0).mean(0)
    detA_med = np.mean([(rng.binomial(RA.astype(int), p_med) > 0).mean(0) for _ in range(5)], 0)
    detA_q = np.mean([(rng.binomial(RA.astype(int), p_cell[:, None]) > 0).mean(0) for _ in range(5)], 0)
    pooled = (detL * mL.sum() + detA * mA.sum()) / (mL.sum() + mA.sum())
    okg = (pooled >= .05) & (pooled <= .95)
    diff = detL - detA_q
    for g in ISO:
        i = var.index(g)
        t4.append(dict(cell_type=ctl, gene=g, n_LN=int(mL.sum()), n_APE=int(mA.sum()), LN=detL[i], APE=detA[i],
                       APE_thin_median_ratio=detA_med[i], APE_quantile_matched=detA_q[i], p_median=p_med,
                       LN_minus_APEmatched=diff[i],
                       pct_rank_among_genes=float((diff[okg] < diff[i]).mean()), n_genes_ref=int(okg.sum()),
                       median_gene_diff=float(np.median(diff[okg])),
                       fisher_p_matched=stats.fisher_exact([[int(round(detL[i] * mL.sum())), int(mL.sum() - round(detL[i] * mL.sum()))],
                                                            [int(round(detA_q[i] * mA.sum())), int(mA.sum() - round(detA_q[i] * mA.sum()))]])[1]))
# (iv) spillover: GC B cells with / without a PC within 15 um (each organ's focus GC)
for o in ("LN", "APE"):
    m = FOC[o]
    tree = cKDTree(xy[m & (ct == "PC")]) if (m & (ct == "PC")).sum() else None
    b = np.flatnonzero(m & (ct == "GCBC"))
    near = np.array([len(x) > 0 for x in tree.query_ball_point(xy[b], 15)]) if tree is not None else np.zeros(len(b), bool)
    for g in ISO:
        v = np.asarray(R[b, var.index(g)].todense()).ravel() > 0
        tab = [[int((v & near).sum()), int((~v & near).sum())], [int((v & ~near).sum()), int((~v & ~near).sum())]]
        sp_rows.append(dict(organ=o, gene=g, n_GCB_nearPC=int(near.sum()), n_GCB_farPC=int((~near).sum()),
                            det_nearPC=v[near].mean() if near.any() else np.nan, det_farPC=v[~near].mean() if (~near).any() else np.nan,
                            fisher_p=stats.fisher_exact(tab)[1] if near.any() and (~near).any() else np.nan,
                            median_lib_near=np.median(tot[b][near]) if near.any() else np.nan, median_lib_far=np.median(tot[b][~near])))
t4 = pd.DataFrame(t4); t4.to_csv(f"{HERE}/t4_gc_isotype.csv", index=False)
spl = pd.DataFrame(sp_rows); spl.to_csv(f"{HERE}/t4_spillover.csv", index=False)
pd.DataFrame(rep_rows).to_csv(f"{HERE}/reproduction_check.csv", index=False)
print(t4.round(3).to_string(index=False)); print(spl.round(3).to_string(index=False))
rc = pd.DataFrame(rep_rows).dropna()
print("reproduction vs cayuga (dom_IGHA1, PC_label): units matched", len(rc), "max |diff|", (rc.local - rc.cayuga).abs().max(),
      "n equal", int((rc.n_local == rc.n_cayuga).sum()))

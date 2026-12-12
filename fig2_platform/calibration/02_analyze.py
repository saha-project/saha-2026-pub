"""CosMx vs Xenium on shared donor cores: analyses 1-6 -> source_data/*.csv.

Input: ../extract/ (pb_*, cells_*, ctrl_* from 01_extract.py), ../shared_core_measurements.csv
Unit of measurement = (sample_id, donor_core); one sample = one section/run.
"""
import json, glob, itertools, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# cohort: "saha" = SAHA healthy multi-organ TMAs (primary); "dulai" = Northwestern/Dulai IBD blocks
# (already published as a CosMx-vs-Xenium comparison, PMID 42049732; here a replication); "all" = both.
import sys
COHORT = sys.argv[1] if len(sys.argv) > 1 else "all"
IN_COHORT = {"all": lambda s: True, "saha": lambda s: "IBD_PD" not in s, "dulai": lambda s: "IBD_PD" in s}[COHORT]
E, O = f"{D}/extract", f"{D}/source_data/{COHORT}"
os.makedirs(O, exist_ok=True)
meta = pd.read_csv(f"{D}/shared_core_measurements.csv")
organ = meta.groupby("donor_core").organ.first()
run = meta.set_index("sample_id").run_id.groupby(level=0).first()
PANEL = {"UCC 1K": "1K", "6K Discovery": "6K", "Multi-tissue (377-plex)": "377", "Xenium 5K": "5K", "Xenium Colon": "Colon"}
PLAT = {"1K": "cosmx", "6K": "cosmx", "377": "xenium", "5K": "xenium", "Colon": "xenium"}

# ---------- load ----------
pbs, cells = {}, []
for f in glob.glob(f"{E}/pb_*.parquet"):
    sid = os.path.basename(f)[3:-8]
    if IN_COHORT(sid):
        pbs[sid] = pd.read_parquet(f)
for f in glob.glob(f"{E}/cells_*.parquet"):
    if IN_COHORT(os.path.basename(f)[6:-8]):
        cells.append(pd.read_parquet(f))
cells = pd.concat(cells, ignore_index=True)
cells["panel"] = cells.panel.map(PANEL)
ctrl = {json.load(open(f))["sample_id"]: json.load(open(f)) for f in glob.glob(f"{E}/ctrl_*.json") if IN_COHORT(os.path.basename(f)[5:-5])}
spanel = cells.groupby("sample_id").panel.first()
shared_cores = set(organ.index) & set(cells.donor_core)

# long table of measurements: (sample, core) -> counts Series
meas = []
for sid, pb in pbs.items():
    for core in pb.index:
        if core in shared_cores:
            meas.append(dict(sample_id=sid, donor_core=core, panel=spanel[sid], platform=PLAT[spanel[sid]],
                             organ=organ[core], run_id=run.get(sid, sid), n_cells=int(pb.loc[core, "n_cells"])))
meas = pd.DataFrame(meas)
# panel -> genes present in EVERY store of that panel (IBD 1K stores ship 950 of 1000 genes, APE TAP03 977)
genes_of = {}
for s, p in spanel.items():
    genes_of[p] = genes_of.get(p, set(pbs[s].columns[1:])) & set(pbs[s].columns[1:])

# ---------- 1. shared cores and shared genes ----------
pairs = [("1K", "377"), ("6K", "377"), ("6K", "5K"), ("6K", "Colon")]
pairs = [(c, x) for c, x in pairs if c in genes_of and x in genes_of]
rows = []
for c, x in pairs:
    cc = set(meas[meas.panel == c].donor_core) & set(meas[meas.panel == x].donor_core)
    g = genes_of[c] & genes_of[x]
    rows.append(dict(pair=f"{c}∩{x}", n_cores=len(cc), n_cosmx_genes=len(genes_of[c]), n_xenium_genes=len(genes_of[x]),
                     n_shared_genes=len(g), cores=";".join(sorted(cc)),
                     organs=";".join(f"{k}:{v}" for k, v in organ[sorted(cc)].value_counts().items())))
    pd.Series(sorted(g), name="gene").to_csv(f"{O}/1_shared_genes_{c}_{x}.csv", index=False)
pairs_df = pd.DataFrame(rows)
pairs_df.to_csv(f"{O}/1_panel_pairs.csv", index=False)
meas.to_csv(f"{O}/1_measurements.csv", index=False)


def counts(sids, core, genes):
    """Pooled raw counts on `genes` for a core across samples."""
    return sum(pbs[s].loc[core, genes].astype(float) for s in sids)


def lcpm(v):
    return np.log1p(v / v.sum() * 1e6)


# ---------- 2. pseudobulk concordance ----------
rho_rows, within_rows, gene_lfc = [], [], []
for c, x in pairs:
    g = sorted(genes_of[c] & genes_of[x])
    cc = sorted(set(meas[meas.panel == c].donor_core) & set(meas[meas.panel == x].donor_core))
    for core in cc:
        sc = meas[(meas.panel == c) & (meas.donor_core == core)].sample_id.tolist()
        sx = meas[(meas.panel == x) & (meas.donor_core == core)].sample_id.tolist()
        vc, vx = counts(sc, core, g), counts(sx, core, g)
        r = spearmanr(vc, vx).correlation
        rp = np.corrcoef(lcpm(vc), lcpm(vx))[0, 1]
        rho_rows.append(dict(pair=f"{c}∩{x}", donor_core=core, organ=organ[core], n_cosmx_runs=len(sc), n_xenium_runs=len(sx),
                             cosmx_counts=vc.sum(), xenium_counts=vx.sum(), spearman_rho=r, pearson_logcpm=rp))
        # every cross-platform run pair and within-platform run pairs (same core, different section/run)
        for a, b in itertools.product(sc, sx):
            within_rows.append(dict(pair=f"{c}∩{x}", donor_core=core, organ=organ[core], comparison="CosMx vs Xenium",
                                    a=a, b=b, spearman_rho=spearmanr(pbs[a].loc[core, g], pbs[b].loc[core, g]).correlation))
        for lab, ss in (("CosMx vs CosMx", sc), ("Xenium vs Xenium", sx)):
            for a, b in itertools.combinations(ss, 2):
                within_rows.append(dict(pair=f"{c}∩{x}", donor_core=core, organ=organ[core], comparison=lab, a=a, b=b,
                                        spearman_rho=spearmanr(pbs[a].loc[core, g], pbs[b].loc[core, g]).correlation))
        l = np.log2((vx / vx.sum() * 1e6 + 1) / (vc / vc.sum() * 1e6 + 1))
        gene_lfc.append(pd.DataFrame(dict(pair=f"{c}∩{x}", donor_core=core, gene=g, log2_xen_over_cosmx=l.values,
                                          cosmx_lcpm=lcpm(vc).values, xenium_lcpm=lcpm(vx).values)))
rho = pd.DataFrame(rho_rows); rho.to_csv(f"{O}/2_core_spearman.csv", index=False)
runpairs = pd.DataFrame(within_rows); runpairs.to_csv(f"{O}/2_runpair_spearman.csv", index=False)
gl = pd.concat(gene_lfc)
gl.to_csv(f"{O}/2_gene_core_lfc.csv", index=False)

# per-gene: across-core Spearman (does the gene rank cores the same way?), mean bias, consistency
gs = []
for (pair, gene), d in gl.groupby(["pair", "gene"]):
    n = len(d)
    r = spearmanr(d.cosmx_lcpm, d.xenium_lcpm).correlation if n >= 5 and d.cosmx_lcpm.nunique() > 1 and d.xenium_lcpm.nunique() > 1 else np.nan
    gs.append(dict(pair=pair, gene=gene, n_cores=n, across_core_rho=r, mean_cosmx_lcpm=d.cosmx_lcpm.mean(),
                   mean_xenium_lcpm=d.xenium_lcpm.mean(), median_log2_ratio=d.log2_xen_over_cosmx.median(),
                   frac_cores_pos=(d.log2_xen_over_cosmx > 0).mean()))
gs = pd.DataFrame(gs)
# centre the ratio within pair (removes the global depth/panel-composition offset)
gs["centred_log2_ratio"] = gs.median_log2_ratio - gs.groupby("pair").median_log2_ratio.transform("median")
gs["systematic_discordant"] = (gs.centred_log2_ratio.abs() > 2) & ((gs.frac_cores_pos >= 0.9) | (gs.frac_cores_pos <= 0.1))
gs["direction"] = np.where(gs.systematic_discordant, np.where(gs.centred_log2_ratio > 0, "Xenium-high", "CosMx-high"), "")
gs.sort_values(["pair", "centred_log2_ratio"]).to_csv(f"{O}/2_gene_concordance.csv", index=False)

# ---------- 3. sensitivity ----------
k = cells[cells.keep & cells.donor_core.isin(shared_cores)].copy()
k["counts_per_um2"] = k.total_counts / k.area_um2
sens = k.groupby(["sample_id", "donor_core", "panel"]).agg(
    platform=("platform", "first"), n_cells=("total_counts", "size"),
    median_counts=("total_counts", "median"), median_genes=("n_genes", "median"),
    median_area_um2=("area_um2", "median"), median_counts_per_um2=("counts_per_um2", "median"),
    total_area_um2=("area_um2", "sum")).reset_index()
sens["organ"] = sens.donor_core.map(organ)
for c, x in pairs:
    g = sorted(genes_of[c] & genes_of[x])
    for p in (c, x):
        m = sens.panel == p
        tot = np.array([pbs[s].loc[d, g].sum() for s, d in zip(sens[m].sample_id, sens[m].donor_core)])
        sens.loc[m, f"mean_shared_counts_{c}_{x}"] = tot / sens[m].n_cells.values
        sens.loc[m, f"shared_counts_per_um2_{c}_{x}"] = tot / sens[m].total_area_um2.values
sens.to_csv(f"{O}/3_sensitivity_by_measurement.csv", index=False)

# ---------- 4. specificity ----------
# Xenium stores without transcripts (IBD) inherit the per-panel negative-probe count from stores that have them
NNEG_XEN = {spanel[s]: c["n_features_by_class"]["NegControlProbe"] for s, c in ctrl.items() if c.get("n_features_by_class")}
spec = []
for sid, d in k.groupby("sample_id"):
    p = spanel[sid]; cj = ctrl[sid]; ngene = cj["n_gene_features"]
    for core, dd in d.groupby("donor_core"):
        row = dict(sample_id=sid, donor_core=core, panel=p, platform=PLAT[p], organ=organ[core], n_cells=len(dd),
                   n_gene_probes=ngene, gene_counts_per_cell=dd.total_counts.mean(),
                   neg_counts_per_cell=dd.neg_counts.mean())
        if PLAT[p] == "cosmx":
            row["n_neg_probes"] = cj["n_neg_probes_cosmx"]
            row["falsecode_counts_per_cell"] = dd.falsecode_counts.mean()
            row["n_falsecode_features"] = cj.get("cosmx_falsecode_features")
        else:
            nf = cj.get("n_features_by_class") or {}
            row["n_neg_probes"] = nf.get("NegControlProbe", NNEG_XEN.get(p, np.nan))
            row["n_falsecode_features"] = nf.get("NegControlCodeword", 0) + nf.get("UnassignedCodeword", 0)
            t = cj.get("tally", {})
            def tsum(cls, incell="True", hq=None):
                return sum(v for kk, v in t.items() if kk.split("|")[0] in cls and kk.split("|")[1] == incell and (hq is None or kk.split("|")[2] == hq))
            gene_in = tsum({"gene"}, hq="True")
            cw_in = tsum({"NegControlCodeword", "UnassignedCodeword"}, hq="True")
            np_in = tsum({"NegControlProbe"}, hq="True")
            # one core per Xenium sample, so store-level tallies are per core
            row["falsecode_counts_per_cell"] = cw_in / gene_in * dd.total_counts.mean() if gene_in else np.nan
            row["tx_negprobe_in_cell_q20"] = np_in; row["tx_codeword_in_cell_q20"] = cw_in; row["tx_gene_in_cell_q20"] = gene_in
        row["neg_probe_rate_per_probe"] = row["neg_counts_per_cell"] / row["n_neg_probes"]
        row["gene_rate_per_probe"] = row["gene_counts_per_cell"] / ngene
        row["neg_to_gene_per_probe_ratio"] = row["neg_probe_rate_per_probe"] / row["gene_rate_per_probe"]
        row["neg_fraction_of_counts"] = row["neg_counts_per_cell"] / (row["neg_counts_per_cell"] + row["gene_counts_per_cell"])
        row["falsecode_per_feature_ratio"] = (row["falsecode_counts_per_cell"] / row["n_falsecode_features"]) / row["gene_rate_per_probe"] if row.get("n_falsecode_features") else np.nan
        spec.append(row)
spec = pd.DataFrame(spec); spec.to_csv(f"{O}/4_specificity_by_measurement.csv", index=False)

# ---------- 5. composition ----------
comp = (k.groupby(["sample_id", "donor_core", "panel", "platform", "cell_type_broad"]).size()
        .groupby(level=[0, 1, 2, 3]).transform(lambda s: s / s.sum()).rename("fraction").reset_index())
comp = comp[~comp.cell_type_broad.isin(["nan", "NA"])]
pooled = (k[~k.cell_type_broad.isin(["nan", "NA"])].groupby(["donor_core", "panel", "cell_type_broad"]).size().groupby(level=[0, 1]).transform(lambda s: s / s.sum())
          .rename("fraction").reset_index())
comp.to_csv(f"{O}/5_composition_by_measurement.csv", index=False)
cagree = []
for c, x in pairs:
    for core in rho[rho.pair == f"{c}∩{x}"].donor_core:
        a = pooled[(pooled.donor_core == core) & (pooled.panel == c)].set_index("cell_type_broad").fraction
        b = pooled[(pooled.donor_core == core) & (pooled.panel == x)].set_index("cell_type_broad").fraction
        if a.empty or b.empty:  # rectum IBD stores carry no labels on either platform
            continue
        u = a.index.union(b.index); a, b = a.reindex(u, fill_value=0), b.reindex(u, fill_value=0)
        m = (a + b) / 2
        jsd = 0.5 * (np.nansum(a * np.log2(a / m).replace(-np.inf, 0)) + np.nansum(b * np.log2(b / m).replace(-np.inf, 0)))
        cagree.append(dict(pair=f"{c}∩{x}", donor_core=core, organ=organ[core], pearson_r=np.corrcoef(a, b)[0, 1],
                           jsd=jsd, l1_half=0.5 * (a - b).abs().sum(), n_types=len(u)))
        for ct in u:
            cagree.append(dict(pair=f"{c}∩{x}", donor_core=core, organ=organ[core], cell_type_broad=ct, cosmx_frac=a[ct], xenium_frac=b[ct]))
ca = pd.DataFrame(cagree)
ca[ca.cell_type_broad.isna()].dropna(axis=1, how="all").to_csv(f"{O}/5_composition_agreement_per_core.csv", index=False)
ca[ca.cell_type_broad.notna()].dropna(axis=1, how="all").to_csv(f"{O}/5_composition_pairs.csv", index=False)

# ---------- 6. variance components (1K∩377, the only pair with enough cores) ----------
g = sorted(genes_of["1K"] & genes_of["377"])
mm = meas[meas.panel.isin(["1K", "377"])]
both = mm.groupby("donor_core").panel.nunique().loc[lambda v: v == 2].index  # drop Xenium-only 377 runs of the 6K cores
mm = mm[mm.donor_core.isin(both)].reset_index(drop=True)
has_rep = (mm.groupby(["donor_core", "panel"]).size() > 1).any()
Y = np.vstack([lcpm(pbs[s].loc[d, g].astype(float)).values for s, d in zip(mm.sample_id, mm.donor_core)])
vc = []
for j, gene in enumerate(g):
    df = mm[["donor_core", "platform", "organ"]].assign(y=Y[:, j])
    if df.y.std() == 0:
        continue
    # sequential SS: organ, core within organ, platform, core x platform; residual = run/section replicate
    # without replicate runs (Dulai) core x platform is saturated: it is folded into the residual
    f = "y ~ C(organ) + C(donor_core) + C(platform)" + (" + C(donor_core):C(platform)" if has_rep else "")
    a1 = anova_lm(smf.ols(f, df).fit(), typ=1)
    ss = a1.sum_sq / a1.sum_sq.sum()
    vc.append(dict(gene=gene, organ=ss.iloc[0], core_within_organ=ss.iloc[1], platform=ss.iloc[2],
                   core_x_platform=ss.iloc[3] if has_rep else np.nan, residual_run=ss.iloc[-1]))
vc = pd.DataFrame(vc); vc.to_csv(f"{O}/6_variance_components_per_gene.csv", index=False)

print(pairs_df[["pair", "n_cores", "n_shared_genes"]])
print(rho.groupby("pair")[["spearman_rho", "pearson_logcpm"]].describe().T)
print(runpairs.groupby(["pair", "comparison"]).spearman_rho.describe())
print(vc.drop(columns="gene").agg(["mean", "median"]).T)

# ---------- 2b. background-aware concordance (uses section-4 negative probes) ----------
# expected background per gene per measurement = in-cell negative-probe counts / number of negative probes
bg = (spec.assign(bg=spec.neg_counts_per_cell * spec.n_cells / spec.n_neg_probes)
      .set_index(["sample_id", "donor_core"]).bg)
det_rows, rb_rows = [], []
for c, x in pairs:
    g = sorted(genes_of[c] & genes_of[x])
    for core in rho[rho.pair == f"{c}∩{x}"].donor_core:
        sc = meas[(meas.panel == c) & (meas.donor_core == core)].sample_id.tolist()
        sx = meas[(meas.panel == x) & (meas.donor_core == core)].sample_id.tolist()
        vc, vx = counts(sc, core, g), counts(sx, core, g)
        bc, bx = sum(bg.get((s, core), np.nan) for s in sc), sum(bg.get((s, core), np.nan) for s in sx)
        dc_, dx_ = vc > 3 * bc, vx > 3 * bx  # ponytail: fixed 3x-background call, not a per-gene Poisson test
        both = dc_ & dx_
        if np.isnan(bx):  # IBD Xenium tables carry no control counts
            dx_ = pd.Series(np.nan, index=g)
        r_both = spearmanr(vc[both], vx[both]).correlation if both.sum() >= 10 and not np.isnan(bx) else np.nan
        r_sub = spearmanr((vc - bc).clip(lower=0), (vx - bx).clip(lower=0)).correlation
        rb_rows.append(dict(pair=f"{c}∩{x}", donor_core=core, organ=organ[core], n_shared=len(g),
                            cosmx_bg_per_gene=bc, xenium_bg_per_gene=bx,
                            frac_detected_cosmx=dc_.mean(), frac_detected_xenium=dx_.mean(), n_detected_both=int(both.sum()) if not np.isnan(bx) else np.nan,
                            rho_all=spearmanr(vc, vx).correlation, rho_detected_both=r_both, rho_bg_subtracted=r_sub))
        det_rows.append(pd.DataFrame(dict(pair=f"{c}∩{x}", donor_core=core, gene=g, cosmx_counts=vc.values, xenium_counts=vx.values,
                                          cosmx_over_bg=(vc / bc).values, xenium_over_bg=(vx / bx).values)))
rb = pd.DataFrame(rb_rows); rb.to_csv(f"{O}/2b_core_spearman_background_aware.csv", index=False)
dd = pd.concat(det_rows)
gdet = dd.groupby(["pair", "gene"]).agg(median_cosmx_over_bg=("cosmx_over_bg", "median"), median_xenium_over_bg=("xenium_over_bg", "median"),
                                         frac_cores_cosmx_detected=("cosmx_over_bg", lambda v: (v > 3).mean()),
                                         frac_cores_xenium_detected=("xenium_over_bg", lambda v: (v > 3).mean())).reset_index()
gs2 = gs.merge(gdet, on=["pair", "gene"])
gs2.sort_values(["pair", "centred_log2_ratio"]).to_csv(f"{O}/2_gene_concordance.csv", index=False)
print(rb.groupby("pair")[["frac_detected_cosmx", "frac_detected_xenium", "n_detected_both", "rho_all", "rho_detected_both", "rho_bg_subtracted"]].median())

# ---------- 2c. core identity: does between-core variation replicate across platforms? ----------
# Profiles are log1p(CP10k) on shared genes, centred per gene within a TMA/cohort group (removes the organ-mean
# profile and per-gene probe efficiency), then correlated core-by-core between two acquisitions.
GROUP = {"APE_A9": "APE_A9", "ILE_A1": "ILE_A1", "PANC_A1": "PANC_A1", "IBD_PD_A1": "IBD_A1", "IBD_PD_A2": "IBD_A2"}
meas["group"] = [next((v for k2, v in GROUP.items() if k2 in s_), "other") for s_ in meas.sample_id]
meas.loc[meas.group == "IBD_A1", "group"] = "IBD_A1_" + meas.loc[meas.group == "IBD_A1", "organ"]
meas["acq"] = meas.panel + ":" + meas.run_id.astype(str)
def prof(grp, acq, genes):
    d = meas[(meas.group == grp) & (meas.acq == acq)]
    P = pd.DataFrame({core: counts(dd.sample_id.tolist(), core, genes) for core, dd in d.groupby("donor_core")}).T
    P = np.log1p(P.div(P.sum(1), axis=0) * 1e4)
    return P - P.mean()
cid = []
for grp in sorted(set(meas.group) - {"other"}):
    acqs = sorted(meas[meas.group == grp].acq.unique())
    for a1, a2 in itertools.combinations(acqs, 2):
        p1, p2 = a1.split(":")[0], a2.split(":")[0]
        if (p1, p2) in pairs: g = sorted(genes_of[p1] & genes_of[p2]); kind = "CosMx vs Xenium"
        elif (p2, p1) in pairs: g = sorted(genes_of[p1] & genes_of[p2]); kind = "CosMx vs Xenium"; a1, a2 = a2, a1
        elif p1 == p2 and p1 in ("1K", "377"): g = sorted(genes_of["1K"] & genes_of["377"]); kind = f"{PLAT[p1].replace('cosmx','CosMx').replace('xenium','Xenium')} run vs run"
        else: continue
        A, B = prof(grp, a1, g), prof(grp, a2, g)
        common = sorted(set(A.index) & set(B.index))
        if len(common) < 3: continue
        A, B = A.loc[common], B.loc[common]
        R = pd.DataFrame(np.corrcoef(A.values, B.values)[:len(common), len(common):], index=common, columns=common)
        off = R.values[~np.eye(len(common), dtype=bool)]
        cid.append(dict(group=grp, acq_a=a1, acq_b=a2, comparison=kind, n_genes=len(g), n_cores=len(common),
                        matched_r=np.diag(R).mean(), unmatched_r=off.mean(),
                        top1_accuracy=(R.values.argmax(1) == np.arange(len(common))).mean(), chance=1 / len(common)))
cid = pd.DataFrame(cid); cid.to_csv(f"{O}/2c_core_identity.csv", index=False)
print(cid.round(2).to_string())

# ---------- 5b. uniform CosMx->Xenium label transfer (03_label_transfer.py output) ----------
if os.path.exists(f"{E}/lt_fractions.csv"):
    lt = pd.read_csv(f"{E}/lt_fractions.csv")
    lt = lt[lt.sample_id.map(IN_COHORT)]
    # CosMx = its own annotation; Xenium = transferred label; cosmx_selfpred = classifier applied back to CosMx
    # (the gap cosmx vs cosmx_selfpred is the classifier's own bias on 115 genes). Runs averaged per core.
    lt["col"] = np.select([(lt.platform == "cosmx") & (lt.source == "label"), (lt.platform == "cosmx") & (lt.source == "pred"),
                           (lt.platform == "xenium") & (lt.source == "pred")], ["cosmx", "cosmx_selfpred", "xenium"], "drop")
    lt = lt[lt.col != "drop"]
    P = lt.groupby(["group", "col", "donor_core", "cell_type_broad"]).fraction.mean().unstack("col", fill_value=0).reset_index()
    P = P[~P.cell_type_broad.isin(["NA", "nan"])]
    P["organ"] = P.donor_core.map(organ)
    P.to_csv(f"{O}/5b_label_transfer_composition.csv", index=False)
    per = P.groupby(["group", "donor_core", "organ"]).apply(lambda d: pd.Series(dict(
        pearson_r=np.corrcoef(d.cosmx, d.xenium)[0, 1], tvd=0.5 * (d.cosmx - d.xenium).abs().sum(),
        tvd_selfpred_vs_xenium=0.5 * (d.cosmx_selfpred - d.xenium).abs().sum(),
        tvd_cosmx_vs_selfpred=0.5 * (d.cosmx - d.cosmx_selfpred).abs().sum()))).reset_index()
    per.to_csv(f"{O}/5b_label_transfer_agreement_per_core.csv", index=False)
    # per cell type: do platforms rank cores the same way? (across cores, within group)
    pt = []
    for (grp, ct), d in P.groupby(["group", "cell_type_broad"]):
        if len(d) >= 4 and d.cosmx.std() > 0 and d.xenium.std() > 0:
            pt.append(dict(group=grp, cell_type_broad=ct, n_cores=len(d), mean_cosmx=d.cosmx.mean(), mean_xenium=d.xenium.mean(),
                           across_core_spearman=spearmanr(d.cosmx, d.xenium).correlation))
    pd.DataFrame(pt).to_csv(f"{O}/5b_label_transfer_per_celltype.csv", index=False)
    print(per.groupby("group")[["pearson_r", "tvd", "tvd_selfpred_vs_xenium", "tvd_cosmx_vs_selfpred"]].median())

"""K2b: is the cohort 2 block-level epithelial score agreement (CosMx 1K vs Xenium 377, 16 blocks, tissue-centred
rho = 0.83) explained by epithelial composition / crypt-surface sampling, and is it specific among epithelial programs?
(R1 M8; R2 minor 11). Written after reading the referee reports; all analyses here are post hoc.

Score definition reused verbatim from B_ibd/ibd_biology/04_block_agreement.py (adj_matrix: epithelial pseudobulk
logCPM minus mean of 20 detection-matched non-candidate genes; composite = mean over panel score genes; tissue-centred).
Inputs: B_ibd/ibd_biology/epi_pb.parquet, block_values.csv; K_quick/outputs/K2_block_cells.csv, K2_gene_features.parquet.
Covariates per block and platform (tissue-centred like the score):
  epi_frac, log epithelial median counts (pseudobulk depth), crypt_share_epi (TA+stem+Paneth labels), goblet share,
  per-lineage fractions, and a label-free crypt-surface index = mean adj(crypt/proliferation genes) - mean adj(surface
  genes) in epithelial pseudobulk (genes below; none is a score gene).
Tests
  (1) Spearman of each platform's score with each covariate (same-platform and other-platform covariate).
  (2) Partial agreement: Spearman of rank residuals of the two scores after OLS on covariate ranks.
  (3) Biology-matched null: 2,000 random gene sets, one gene drawn per score gene from its 15 nearest non-candidate
      genes in standardised (log10 epithelial detection, epithelial specificity, crypt-vs-surface log2FC) space;
      also detection-only and detection+specificity variants. Raw and epi_frac-adjusted agreement for each draw.
  (4) Other epithelial programs (proliferation, crypt/stem, surface/absorptive, goblet): cross-platform agreement.
  (5) Score vs pathology label (tissue-centred, exact Mann-Whitney), figure.
Outputs: K_quick/outputs/K2_*.csv, K2_ibd_score.png/.pdf
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import re
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

CR = Path(SAHA_DATA_DIR, "analysis")
IB, OUT = CR / "B_ibd/ibd_biology", CR / "K_quick/outputs"
src = open(IB / "03_epithelial.py").read()
CAND = set(re.findall(r"[A-Z0-9/-]+", " ".join(re.findall(r'"([A-Z0-9/ -]+)"\.split\(\)', src))))
CTRL_EXCL = re.compile(r"^(IG[HKL]|JCHAIN|HLA-|CXCL|CCL|S100|GBP|IFI|ISG|MX[12]$|OAS|STAT|IRF|CD74|CIITA|SAA|REG|DEFA|LCN|DUOX|"
                       r"NOS|PI3|MMP|TNF|IL\d|C[1-9][A-Z]?$|CFB|SERPIN|Neg|NEG|System|BLANK|Blank|Unassigned|antisense|Deprecated|Intergenic)")
assert len(CAND) == 46
DS = {"1K": "C2_CosMx1K", "377": "C2_Xenium377"}
SCORE = {"1K": ["LCN2", "REG1A", "CXCL5", "CXCL8", "SAA1/2", "DMBT1", "CEACAM6", "OLFM4"],
         "377": ["CXCL2", "CXCL6", "DMBT1", "CFB", "SERPINB3"]}
PROGRAMS = {  # other epithelial programs, genes per panel (none is a score gene)
    "proliferation": {"1K": "MKI67 TOP2A PCNA BIRC5 UBE2C TYMS STMN1", "377": "MKI67 TOP2A PCNA CDK1 UBE2C"},
    "crypt_stem": {"1K": "LGR5 SOX9 EPHB2 EPHB3 MYC", "377": "LGR5 MYC"},
    "surface_absorptive": {"1K": "KRT20 CEACAM1 SELENOP", "377": "KRT20 SLC26A3 CA4 AQP8"},
    "goblet": {"1K": "AGR2 FCGBP", "377": "CLCA1"},
}
POS_CRYPT = {"1K": "MKI67 TOP2A PCNA BIRC5 UBE2C TYMS STMN1 LGR5 SOX9 EPHB2 EPHB3 MYC", "377": "MKI67 TOP2A PCNA CDK1 UBE2C LGR5 MYC"}
POS_SURF = {"1K": "KRT20 CEACAM1 SELENOP", "377": "KRT20 SLC26A3 CA4 AQP8"}
pb = pd.read_parquet(IB / "epi_pb.parquet")
pb = pb[pb.dataset.isin(DS.values())]


def adj_matrix(ds, st="all"):
    """verbatim logic of 04_block_agreement.adj_matrix"""
    s = pb[(pb.dataset == ds) & (pb.set == st)].groupby(["unit", "gene"])[["sum", "ndet"]].sum().reset_index()
    nc = pb[(pb.dataset == ds) & (pb.set == st)].drop_duplicates("section").groupby("unit").ncell.sum()
    s = s[s.unit.map(nc) >= 100]
    tot = s.groupby("unit")["sum"].transform("sum")
    L = s.assign(l=np.log2(1e6 * s["sum"] / tot + 1)).pivot(index="unit", columns="gene", values="l")
    a = pb[(pb.dataset == ds) & (pb.set == "all")].groupby("gene")[["ndet", "ncell"]].sum()
    det = a.ndet / pb[(pb.dataset == ds) & (pb.set == "all")].drop_duplicates("section").ncell.sum()
    pool = det[(det > 0) & ~det.index.isin(CAND) & ~det.index.to_series().str.match(CTRL_EXCL)]
    A = {}
    for g in L.columns:
        if det.get(g, 0) <= 0:
            continue
        c = (np.log10(pool.drop(g, errors="ignore")) - np.log10(det[g])).abs().nsmallest(20).index
        A[g] = L[g] - L[c].mean(1)
    return pd.DataFrame(A), pool


A = {k: adj_matrix(v) for k, v in DS.items()}
units = A["1K"][0].index.intersection(A["377"][0].index)
tis = pd.Series([u.split("_")[1] for u in units], index=units)
tc = lambda v: v - v.groupby(tis).transform("mean")
score = {k: tc(A[k][0].loc[units, SCORE[k]].mean(1)) for k in DS}
rho_obs = stats.spearmanr(score["1K"], score["377"]).statistic
assert abs(rho_obs - 0.8294) < 1e-3, rho_obs  # reproduces Fig 6E

# ---------------- covariates ----------------
BC = pd.read_csv(OUT / "K2_block_cells.csv")
cov = {}
for k, ds in DS.items():
    b = BC[BC.dataset == ds].set_index("unit").loc[units]
    c = pd.DataFrame(index=units)
    c["epi_frac"] = b.epi_frac; c["log_epi_median_counts"] = np.log(b.epi_median_counts)
    c["crypt_share_epi"] = b.crypt_share_epi; c["goblet_share_epi"] = b.goblet_share_epi
    for col in ["frac_Plasma", "frac_Myeloid", "frac_T/NK", "frac_Mesenchymal", "frac_B", "frac_Endothelial"]:
        c[col] = b[col]
    Ak = A[k][0].loc[units]
    pc = [g for g in POS_CRYPT[k].split() if g in Ak]; ps = [g for g in POS_SURF[k].split() if g in Ak]
    c["crypt_surface_index"] = Ak[pc].mean(1) - Ak[ps].mean(1)
    cov[k] = c.apply(tc)
COVS = list(cov["1K"].columns)

rows = []
for k in DS:
    for other in DS:
        for cv in COVS:
            r = stats.spearmanr(score[k], cov[other][cv])
            rows.append(dict(score=k, covariate_platform=other, covariate=cv, rho=r.statistic, p=r.pvalue))
T1 = pd.DataFrame(rows); T1.to_csv(OUT / "K2_score_vs_covariates.csv", index=False)


def resid(y, X):
    """rank-based residual of y on columns of X (OLS on ranks, intercept)."""
    yr = stats.rankdata(y)
    if X is None or X.shape[1] == 0:
        return yr
    Xr = np.column_stack([np.ones(len(y))] + [stats.rankdata(X[:, j]) for j in range(X.shape[1])])
    return yr - Xr @ np.linalg.lstsq(Xr, yr, rcond=None)[0]


def partial(s1, s3, adj):
    """adj: list of (platform, covariate); each score residualised on the SAME covariate matrix"""
    X = np.column_stack([cov[p][c].to_numpy() for p, c in adj]) if adj else None
    return stats.spearmanr(resid(s1.to_numpy(), X), resid(s3.to_numpy(), X)).statistic


def own_partial(s1, s3, cv):
    """each platform's score residualised on its OWN platform's covariate"""
    return stats.spearmanr(resid(s1.to_numpy(), cov["1K"][[cv]].to_numpy()),
                           resid(s3.to_numpy(), cov["377"][[cv]].to_numpy())).statistic


ADJ = {"none": [], "epi_frac(both platforms)": [("1K", "epi_frac"), ("377", "epi_frac")],
       "crypt_share(both)": [("1K", "crypt_share_epi"), ("377", "crypt_share_epi")],
       "crypt_surface_index(both)": [("1K", "crypt_surface_index"), ("377", "crypt_surface_index")],
       "epi_depth(both)": [("1K", "log_epi_median_counts"), ("377", "log_epi_median_counts")],
       "plasma_frac(both)": [("1K", "frac_Plasma"), ("377", "frac_Plasma")],
       "epi_frac+crypt_index+depth (377 labels)": [("377", "epi_frac"), ("377", "crypt_surface_index"), ("377", "log_epi_median_counts")],
       "epi_frac+crypt_index+depth (1K labels)": [("1K", "epi_frac"), ("1K", "crypt_surface_index"), ("1K", "log_epi_median_counts")]}
rows = [dict(adjustment=n, rho=partial(score["1K"], score["377"], a)) for n, a in ADJ.items()]
rows += [dict(adjustment=f"own-platform {cv}", rho=own_partial(score["1K"], score["377"], cv))
         for cv in ["epi_frac", "crypt_share_epi", "crypt_surface_index", "log_epi_median_counts"]]
T2 = pd.DataFrame(rows)

# ---------------- biology-matched null ----------------
F = pd.read_parquet(OUT / "K2_gene_features.parquet")
FEATS = {"detection": ["ldet"], "detection+epi_spec": ["ldet", "epi_spec"], "detection+epi_spec+crypt": ["ldet", "epi_spec", "crypt_lfc"]}
NDRAW, KNN = 2000, 15
null_rows, match_rows = [], []
for fname, fcols in FEATS.items():
    nbrs = {}
    for k, ds in DS.items():
        f = F[F.dataset == ds].set_index("gene")
        f = f[f.epi_det > 0].assign(ldet=lambda x: np.log10(x.epi_det))
        Z = (f[fcols] - f[fcols].mean()) / f[fcols].std()
        pool = [g for g in A[k][1].index if g in Z.index and g in A[k][0].columns]
        for g in SCORE[k]:
            d = ((Z.loc[pool] - Z.loc[g]) ** 2).sum(1) ** 0.5
            nb = d.nsmallest(KNN).index.tolist(); nbrs[(k, g)] = nb
            if fname == "detection+epi_spec+crypt":
                match_rows.append(dict(platform=k, gene=g, **{c: f.loc[g, c] for c in ["epi_det", "epi_spec", "crypt_lfc"]},
                                       **{f"nbr_median_{c}": f.loc[nb, c].median() for c in ["epi_det", "epi_spec", "crypt_lfc"]},
                                       neighbours=" ".join(nb)))
    rng = np.random.default_rng(1)
    for i in range(NDRAW):
        s = {}
        for k in DS:
            pick, used = [], set()
            for g in SCORE[k]:
                cands = [x for x in nbrs[(k, g)] if x not in used]
                x = rng.choice(cands); used.add(x); pick.append(x)
            s[k] = tc(A[k][0].loc[units, pick].mean(1))
        null_rows.append(dict(null=fname, draw=i, rho=stats.spearmanr(s["1K"], s["377"]).statistic,
                              rho_adj_epi_frac=partial(s["1K"], s["377"], ADJ["epi_frac(both platforms)"]),
                              rho_adj_crypt_index=partial(s["1K"], s["377"], ADJ["crypt_surface_index(both)"])))
N = pd.DataFrame(null_rows); N.to_csv(OUT / "K2_null_draws.csv", index=False)
pd.DataFrame(match_rows).to_csv(OUT / "K2_null_matching.csv", index=False)
obs = {"rho": rho_obs, "rho_adj_epi_frac": T2.set_index("adjustment").rho["epi_frac(both platforms)"],
       "rho_adj_crypt_index": T2.set_index("adjustment").rho["crypt_surface_index(both)"]}
NS = []
for fname, g in N.groupby("null"):
    for m, o in obs.items():
        NS.append(dict(null=fname, statistic=m, observed=o, null_median=g[m].median(), null_95=g[m].quantile(0.95),
                       null_99=g[m].quantile(0.99), percentile=(g[m] < o).mean(), p_perm=(1 + (g[m] >= o).sum()) / (1 + len(g))))
NS = pd.DataFrame(NS); NS.to_csv(OUT / "K2_null_summary.csv", index=False)

# ---------------- other epithelial programs ----------------
P = []
for name, gs in PROGRAMS.items():
    s = {k: tc(A[k][0].loc[units, [g for g in gs[k].split() if g in A[k][0]]].mean(1)) for k in DS}
    P.append(dict(program=name, genes_1K=gs["1K"], genes_377=gs["377"], rho=stats.spearmanr(s["1K"], s["377"]).statistic,
                  p=stats.spearmanr(s["1K"], s["377"]).pvalue,
                  rho_adj_epi_frac=partial(s["1K"], s["377"], ADJ["epi_frac(both platforms)"]),
                  rho_with_score_1K=stats.spearmanr(s["1K"], score["1K"]).statistic,
                  rho_with_score_377=stats.spearmanr(s["377"], score["377"]).statistic))
P.insert(0, dict(program="epithelial gene score (UP_EPI)", genes_1K=" ".join(SCORE["1K"]), genes_377=" ".join(SCORE["377"]),
                 rho=rho_obs, p=stats.spearmanr(score["1K"], score["377"]).pvalue,
                 rho_adj_epi_frac=obs["rho_adj_epi_frac"], rho_with_score_1K=1.0, rho_with_score_377=1.0))
P = pd.DataFrame(P); P.to_csv(OUT / "K2_other_programs.csv", index=False)

# ---------------- pathology label ----------------
BV = pd.read_csv(IB / "block_values.csv").set_index("unit").loc[units]
lab = []
for k in DS:
    inf, ni = score[k][BV.state == "Inflamed"], score[k][BV.state == "Non-inflamed"]
    lab.append(dict(platform=k, n_inf=len(inf), n_ni=len(ni), median_inf=inf.median(), median_ni=ni.median(),
                    p_mwu=stats.mannwhitneyu(inf, ni, method="exact").pvalue,
                    auc=stats.mannwhitneyu(inf, ni, method="exact").statistic / (len(inf) * len(ni))))
L = pd.DataFrame(lab); L.to_csv(OUT / "K2_score_vs_pathology.csv", index=False)
T2.to_csv(OUT / "K2_partial_agreement.csv", index=False)
pd.concat({k: pd.concat([score[k].rename("score"), cov[k]], axis=1) for k in DS}, names=["platform", "unit"]).join(
    BV[["state"]], on="unit").to_csv(OUT / "K2_block_table_tissue_centred.csv")

# ---------------- figure ----------------
fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
col = BV.state.map({"Inflamed": "#b2182b", "Non-inflamed": "#2166ac"})
mk = {"Ileum": "o", "Rectum": "s"}
for t in mk:
    m = tis == t
    ax[0].scatter(score["1K"][m], score["377"][m], c=col[m], marker=mk[t], s=40, label=t)
ax[0].set(xlabel="CosMx 1K score (tissue-centred)", ylabel="Xenium 377 score", title=f"rho = {rho_obs:.2f}; adj. epi frac {obs['rho_adj_epi_frac']:.2f}")
ax[0].legend(fontsize=7)
for k, c in (("1K", "#4d4d4d"), ("377", "#e08214")):
    r = stats.spearmanr(score[k], cov[k].epi_frac).statistic
    ax[1].scatter(cov[k].epi_frac, score[k], c=c, s=25, label=f"{k}: rho {r:.2f}")
ax[1].set(xlabel="epithelial fraction (own platform, tissue-centred)", ylabel="score", title="score vs epithelial fraction"); ax[1].legend(fontsize=7)
for fname, c in zip(FEATS, ["#bdbdbd", "#74add1", "#313695"]):
    ax[2].hist(N[N.null == fname].rho, bins=40, histtype="step", color=c, label=fname, density=True)
ax[2].axvline(rho_obs, color="#b2182b"); ax[2].set(xlabel="cross-platform rho", title="matched random gene sets"); ax[2].legend(fontsize=6)
for i, k in enumerate(DS):
    for j, st in enumerate(["Non-inflamed", "Inflamed"]):
        v = score[k][BV.state == st]
        ax[3].scatter(np.full(len(v), i * 2.5 + j) + np.random.default_rng(0).uniform(-.15, .15, len(v)), v,
                      c="#2166ac" if j == 0 else "#b2182b", s=25)
ax[3].set_xticks([0, 1, 2.5, 3.5], ["1K NI", "1K INF", "377 NI", "377 INF"]); ax[3].set(ylabel="score", title="score vs pathology label")
fig.tight_layout(); fig.savefig(OUT / "K2_ibd_score.png", dpi=200); fig.savefig(OUT / "K2_ibd_score.pdf")

pd.set_option("display.width", 220)
print("observed", rho_obs)
print(T1[T1.score == T1.covariate_platform].round(3).to_string(index=False))
print(T1[T1.score != T1.covariate_platform].round(3).to_string(index=False))
print(T2.round(3).to_string(index=False)); print(NS.round(3).to_string(index=False)); print(P.round(3).to_string(index=False))
print(L.round(3).to_string(index=False)); print(pd.DataFrame(match_rows).drop(columns="neighbours").round(2).to_string(index=False))

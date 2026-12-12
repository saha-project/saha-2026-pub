"""Epithelial inflammatory state in IBD, pseudobulk of epithelial-labelled cells only (epi_pb.parquet from 01_load.py).

Pre-specified genes (literature IBD epithelial response; each used only where on the panel):
  UP_EPI  (epithelium-intrinsic): DUOX2 DUOXA2 LCN2 PI3 REG1A REG3A REG4 NOS2 CXCL1 CXCL2 CXCL3 CXCL5 CXCL6 CXCL8
          SAA1 SAA2 SAA1/2 DMBT1 CFB CEACAM6 OLFM4 SERPINB3 PLA2G2A TNIP3
  UP_IFN  (IFN / MHC-II on epithelium; shared with immune cells, so most spillover-prone):
          HLA-DRA CD74 CIITA STAT1 IRF1 GBP1 GBP5 CXCL9 CXCL10 IDO1 CD274
  UP_MYE  (also myeloid/neutrophil, spillover-prone): S100A8 S100A9 LYZ
  DOWN    (goblet / absorptive loss): MUC2 TFF3 CLCA1 SPINK4 AQP8 HMGCS2 SLC26A2 CA1
Composites per unit = mean control-adjusted expression over the set's genes: UP (= UP_EPI+UP_IFN+UP_MYE, PRIMARY), UP_EPI,
UP_IFN, DOWN (expected negative). In each contrast the composite uses only genes present in BOTH compared datasets
(matters for C1, 6K vs 1K; fixed after a first run that averaged different gene sets per panel - a bug, not a rule change).
Pseudobulk: raw counts summed over all epithelial cells of a unit (sections pooled); logCPM = log2(1e6*count/total + 1).
Detection-matched controls: per dataset, 20 genes with epithelial detection rate (pooled) nearest on log10 scale to the
tested gene, drawn from panel genes that are not candidates and not Ig/HLA/chemokine/S100/IFN/complement/MMP/cytokine
/control probes (regex in CTRL_EXCL), detection > 0. Control-adjusted expression adj_g = logCPM_g - mean logCPM(controls).
Specificity = between-group difference in adj_g (= gene log2FC minus the mean log2FC of its 20 controls); the per-gene
percentile of the gene's log2FC among its controls' log2FCs is also reported.
Spillover control: 'interior' set = epithelial cells with no non-epithelial cell centroid within 10 um (not for 6K/5K).
Depth: pseudobulk ratios are depth-normalised; control genes absorb residual detection effects (no thinning).
Units: patient (cohort 1), donor (healthy), block (cohort 2); units with < 100 epithelial cells dropped.
Contrasts (as 02_isotype.py): C1 cohort 1 (6K) vs healthy (1K); C2a cohort 2 CosMx 1K INF vs NI tissue-centred;
C2b cohort 2 Xenium 377 INF vs NI tissue-centred (same blocks); within-tissue descriptive; C2c CosMx 6K / Xenium 5K
4 rectum blocks descriptive; S1 cohort 2 ileum (1K) vs healthy ileum (1K). Exact two-sided Mann-Whitney on units.
BH within each contrast x set over the 4 composites; per gene BH within contrast x set over genes.

PRE-STATED REPLICATION RULE (written before running): the epithelial response replicates if the UP composite
specificity is > 0 in C1, C2a AND C2b, with BH q < 0.05 in at least one, AND the same sign holds in the interior set for
all three. A single gene replicates if it is on >= 2 of the three panels (6K, 1K, 377), specificity > 0 in every contrast
where present, BH q < 0.05 in at least one, and same sign in the interior set.
Outputs: epi_units.csv, epi_tests.csv, epi_controls.csv
"""
import os, re
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
UP_EPI = "DUOX2 DUOXA2 LCN2 PI3 REG1A REG3A REG4 NOS2 CXCL1 CXCL2 CXCL3 CXCL5 CXCL6 CXCL8 SAA1 SAA2 SAA1/2 DMBT1 CFB CEACAM6 OLFM4 SERPINB3 PLA2G2A TNIP3".split()
UP_IFN = "HLA-DRA CD74 CIITA STAT1 IRF1 GBP1 GBP5 CXCL9 CXCL10 IDO1 CD274".split()
UP_MYE = "S100A8 S100A9 LYZ".split()
DOWN = "MUC2 TFF3 CLCA1 SPINK4 AQP8 HMGCS2 SLC26A2 CA1".split()
SETS = {"UP": UP_EPI + UP_IFN + UP_MYE, "UP_EPI": UP_EPI, "UP_IFN": UP_IFN, "DOWN": DOWN}
CAND = set(sum(SETS.values(), []))
CTRL_EXCL = re.compile(r"^(IG[HKL]|JCHAIN|HLA-|CXCL|CCL|S100|GBP|IFI|ISG|MX[12]$|OAS|STAT|IRF|CD74|CIITA|SAA|REG|DEFA|LCN|DUOX|"
                       r"NOS|PI3|MMP|TNF|IL\d|C[1-9][A-Z]?$|CFB|SERPIN|Neg|NEG|System|BLANK|Blank|Unassigned|antisense|Deprecated|Intergenic)")
NCTRL, MIN_EPI = 20, 100
PANEL = {"C1_CosMx6K": "6K", "C2_CosMx6K": "6K", "H_CosMx1K": "1K", "C2_CosMx1K": "1K", "C2_Xenium377": "377", "C2_Xenium5K": "5K"}

pb = pd.read_parquet(f"{HERE}/epi_pb.parquet")
meta = pb.groupby(["dataset", "unit"], as_index=False).agg(tissue=("tissue", "first"), state=("state", "first"))
U = pb.groupby(["dataset", "unit", "set", "gene"], as_index=False)[["sum", "ndet"]].sum()
nc = pb.drop_duplicates(["dataset", "section", "set"]).groupby(["dataset", "unit", "set"], as_index=False).ncell.sum()
U = U.merge(nc, on=["dataset", "unit", "set"])
U = U[U.ncell >= MIN_EPI]
U["total"] = U.groupby(["dataset", "unit", "set"])["sum"].transform("sum")
U["lcpm"] = np.log2(1e6 * U["sum"] / U["total"] + 1)

# detection-matched controls per dataset (from the 'all' set)
CTRL = {}
crow = []
for ds, s in U[U.set == "all"].groupby("dataset"):
    t = s.groupby("gene")[["ndet", "ncell"]].sum(); det = t.ndet / t.ncell
    pool = det[(det > 0) & ~det.index.isin(CAND) & ~det.index.to_series().str.match(CTRL_EXCL)]
    for g in CAND & set(det.index):
        if det[g] <= 0:
            continue
        c = (np.log10(pool) - np.log10(det[g])).abs().nsmallest(NCTRL).index.tolist()
        CTRL[(ds, g)] = c
        crow.append(dict(dataset=ds, gene=g, det=det[g], ctrl_det_median=float(pool[c].median()), controls=" ".join(c)))
pd.DataFrame(crow).to_csv(f"{HERE}/epi_controls.csv", index=False)

W = U.pivot_table(index=["dataset", "unit", "set"], columns="gene", values="lcpm")
rows = []
for (ds, unit, st), r in W.iterrows():
    for g in CAND:
        if (ds, g) not in CTRL:
            continue
        cv = r[CTRL[(ds, g)]]
        rows.append(dict(dataset=ds, unit=unit, set=st, gene=g, lcpm=r[g], ctrl_mean=cv.mean(), adj=r[g] - cv.mean(),
                         **{f"c{i}": v for i, v in enumerate(cv.to_numpy())}))
G = pd.DataFrame(rows).merge(meta, on=["dataset", "unit"])
G.drop(columns=[c for c in G if re.fullmatch(r"c\d+", c)]).to_csv(f"{HERE}/epi_units.csv", index=False)
GENES_IN = G.groupby("dataset").gene.apply(set).to_dict()


def composites(datasets, tag):
    """composite rows (gene='[SET]') over genes present in all of `datasets`"""
    common = set.intersection(*[GENES_IN[d] for d in datasets])
    out = []
    for name, genes in SETS.items():
        gs = [g for g in genes if g in common]
        if not gs:
            continue
        s = G[G.dataset.isin(datasets) & G.gene.isin(gs)].groupby(["dataset", "unit", "set", "tissue", "state"], as_index=False).agg(
            adj=("adj", "mean"), lcpm=("lcpm", "mean"), n_genes=("gene", "nunique"))
        out.append(s.assign(gene=f"[{name}]", scope=tag, genes=" ".join(gs)))
    return pd.concat(out, ignore_index=True)


C = pd.concat([composites(["C1_CosMx6K", "H_CosMx1K"], "C1"), composites(["C2_CosMx1K", "H_CosMx1K"], "1K"),
               composites(["C2_Xenium377"], "377"), composites(["C2_CosMx6K"], "6K"), composites(["C2_Xenium5K"], "5K")])
C.to_csv(f"{HERE}/epi_composites.csv", index=False)
SCOPE = {"C1 cohort1 vs healthy": "C1", "C2a cohort2 1K": "1K", "C2b cohort2 377": "377", "S1 cohort2 ileum (1K) vs healthy (1K)": "1K"}


def mwu(a, b):
    return stats.mannwhitneyu(a, b, alternative="two-sided", method="exact").pvalue if len(a) and len(b) else np.nan


def ctrl_pct(a, b):
    """percentile of the gene's raw log2FC among its controls' log2FCs (per-gene rows only)"""
    cc = [c for c in a.columns if re.fullmatch(r"c\d+", c)]
    if not cc or a[cc].isna().all().all():
        return np.nan
    fc_g = a.lcpm.mean() - b.lcpm.mean()
    fc_c = a[cc].mean() - b[cc].mean()
    return float((fc_c < fc_g).mean())


def contrast(a, b, name, val="adj"):
    return dict(contrast=name, n=f"{len(a)} v {len(b)}", spec=a[val].mean() - b[val].mean(),
                raw_lfc=a.lcpm.mean() - b.lcpm.mean(), ctrl_pct=ctrl_pct(a, b), p=mwu(a[val], b[val]))


def groups():
    for k, s in G.groupby(["set", "gene"]):
        yield k, s, None
    for k, s in C.groupby(["set", "gene", "scope"]):
        yield k[:2], s, k[2]


out = []
for (st, g), s, scope in groups():
    base = dict(set=st, gene=g)
    ok_scope = lambda name: scope is None or SCOPE.get(name) == scope
    a, b = s[s.dataset == "C1_CosMx6K"], s[s.dataset == "H_CosMx1K"]
    if len(a) and len(b) and ok_scope("C1 cohort1 vs healthy"):
        out.append(dict(base, **contrast(a, b, "C1 cohort1 vs healthy")))
    for ds, lab in (("C2_CosMx1K", "C2a cohort2 1K"), ("C2_Xenium377", "C2b cohort2 377")):
        c = s[s.dataset == ds].copy()
        if c.empty or not ok_scope(lab):
            continue
        c["adj_tc"] = c.adj - c.groupby("tissue").adj.transform("mean")
        a, b = c[c.state == "Inflamed"], c[c.state == "Non-inflamed"]
        r = contrast(a, b, f"{lab} INF vs NI (tissue-centred)", "adj_tc")
        out.append(dict(base, **r))
        for tis in ("Rectum", "Ileum"):
            out.append(dict(base, **contrast(a[a.tissue == tis], b[b.tissue == tis], f"{lab}-{tis} INF vs NI")))
    a, b = s[(s.dataset == "C2_CosMx1K") & (s.tissue == "Ileum")], s[s.dataset == "H_CosMx1K"]
    if len(a) and len(b) and ok_scope("S1 cohort2 ileum (1K) vs healthy (1K)"):
        out.append(dict(base, **contrast(a, b, "S1 cohort2 ileum (1K) vs healthy (1K)")))
T = pd.DataFrame(out)
T["q"] = np.nan
iscomp = T.gene.str.startswith("[")
for _, g in T.groupby(["contrast", "set", iscomp]):
    ok = g.p.notna()
    if ok.any():
        T.loc[g.index[ok], "q"] = stats.false_discovery_control(g.p[ok], method="bh")
T["panel_genes"] = T.gene.map(lambda g: " ".join(sorted({PANEL[d] for d in G[G.gene == g].dataset.unique()})) if not g.startswith("[") else "")
T.to_csv(f"{HERE}/epi_tests.csv", index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
MAIN = ["C1 cohort1 vs healthy", "C2a cohort2 1K INF vs NI (tissue-centred)", "C2b cohort2 377 INF vs NI (tissue-centred)"]
print("genes on each panel:", G[~G.gene.str.startswith("[")].groupby("dataset").gene.nunique().to_dict())
print("composite genes by scope:\n" + C[C.set == "all"].drop_duplicates(["scope", "gene"])[["scope", "gene", "n_genes", "genes"]].to_string(index=False))
print("\nCOMPOSITES")
print(T[iscomp].sort_values(["gene", "set", "contrast"]).round(4).to_string(index=False))
print("\nPER GENE (main contrasts, set all)")
pg = T[~iscomp & T.contrast.isin(MAIN)].pivot_table(index="gene", columns=["set", "contrast"], values=["spec", "q"])
print(T[~iscomp & T.contrast.isin(MAIN) & (T.set == "all")].pivot_table(index=["gene", "panel_genes"], columns="contrast",
      values=["spec", "q"]).round(3).to_string())
print("\nC2c descriptive (6K, 5K; adj composites):")
print(C[C.dataset.isin(["C2_CosMx6K", "C2_Xenium5K"]) & (C.set == "all")].pivot_table(
    index=["dataset", "unit", "state"], columns="gene", values="adj").round(3).to_string())

# rule
def get(c, g, st):
    r = T[(T.contrast == c) & (T.gene == g) & (T.set == st)]
    return r.iloc[0] if len(r) else None
up = [get(c, "[UP]", "all") for c in MAIN]
upi = [get(c, "[UP]", "interior") for c in MAIN]
ok = all(r.spec > 0 for r in up) and min(r.q for r in up) < 0.05 and all(r is not None and r.spec > 0 for r in upi)
print("\nRULE [UP]:", [(r.contrast.split()[0], round(r.spec, 3), round(r.q, 3)) for r in up],
      "interior:", [round(r.spec, 3) for r in upi], "->", "REPLICATES" if ok else "DOES NOT REPLICATE")
rep = []
for g in sorted(CAND):
    rs = [get(c, g, "all") for c in MAIN]; ri = [get(c, g, "interior") for c in MAIN]
    present = [r for r in rs if r is not None and not np.isnan(r.spec)]
    if len(present) < 2:
        continue
    passes = all(r.spec > 0 for r in present) and min(r.q for r in present) < 0.05 and \
        all(r.spec > 0 for r in ri if r is not None and not np.isnan(r.spec))
    rep.append(dict(gene=g, n_contrasts=len(present), all_pos=all(r.spec > 0 for r in present),
                    min_q=min(r.q for r in present), replicates=passes))
print(pd.DataFrame(rep).round(3).to_string(index=False))

"""Plasma-cell isotype shift in IBD (Fig 5F isotype machinery applied to disease).

Biology to recover: IgG plasma cells expand in inflamed Crohn's mucosa (Martin 2019 Cell, GIMATS); IgA dominates healthy gut.

Panels (checked before writing this, 01_load.py): Ig heavy-chain probes exist ONLY on CosMx.
  cohort 1 CosMx 6K: IGHA1, IGHG1/2 (one probe), IGHM, IGHD, IGKC, JCHAIN     (no IGHA2, IGHG3/4)
  healthy + cohort 2 CosMx 1K: IGHA1, IGHG1, IGHG2, IGHM, IGHD, IGKC, JCHAIN   (no IGHA2, IGHG3/4)
  cohort 2 CosMx 6K: as cohort 1 6K
  Xenium 377 and Xenium 5K: NO IGH/IGK/JCHAIN probes (5K has IGHE only) -> isotype cannot be measured on Xenium.
  IgA2 is on no panel. IgG-any = IGHG1+IGHG2 on 1K, the IGHG1/2 probe on 6K (same quantity). IgG1 alone only on 1K.

Plasma-cell definitions (all reported):
  marker  (primary; Fig 5F rule) IGHA1+IGHG+IGHM+IGHD+IGKC+JCHAIN raw >= 10 and >= 30% of nCount, applied AFTER binomial
          thinning of every cell to common depth T = min over the four Ig datasets of the median nCount of label-defined
          plasma cells (cells below T untouched; 5 thinning replicates averaged; seed 1)
  label   ct_major == 'Plasma' (thinned counts too), needs >= 1 heavy-chain count to be called
  highIg  marker-defined AND heavy-chain total (IGHA1+IGHG+IGHM+IGHD) >= 10 after thinning (spillover control: cells
          whose isotype call rests on many own-transcripts)
Per unit readouts:
  igg_share  pooled IGHG / (IGHA1 + IGHG) over the unit's plasma cells (self-normalising ratio; PRIMARY), analysed as logit
  dom_IgG, dom_IgA1, dom_IgM  fraction of plasma cells whose largest heavy-chain count (strict max among IGHA1, IGHG,
          IGHM, IGHD; ties dropped) is that isotype
  dom_IgG1 (1K only, IGHG1 strict max among IGHA1, IGHG1, IGHG2, IGHM, IGHD) descriptive
Units: patient (cohort 1, 6), donor (healthy, 4), block (cohort 2). Units with < 20 plasma cells dropped. Never cell P values.
Contrasts:
  C1   cohort 1 (6K) vs healthy reference (1K), exact two-sided Mann-Whitney on units
  C2a  cohort 2 CosMx 1K inflamed (8) vs non-inflamed (8) blocks, tissue-centred (unit value minus its tissue mean),
       exact two-sided Mann-Whitney; within-tissue (rectum 6 v 4, ileum 2 v 4) descriptive
  C2b  cohort 2 Xenium 377 - IMPOSSIBLE (no Ig probes); stated here before running
  C2c  cohort 2 CosMx 6K, 4 rectum blocks (healthy I0400, non-inflamed I0355, inflamed I0380, I0387) descriptive
  S1   cohort 2 ileum (1K) vs healthy ileum (1K): same panel, removes the 6K-vs-1K panel confound of C1 (supporting)
BH within each contrast over the 4 readouts (igg_share, dom_IgG, dom_IgA1, dom_IgM) for the primary (marker) definition.

PRE-STATED REPLICATION RULE (written before running): an IgG shift replicates if igg_share (marker, thinned) is higher
in disease/inflammation in BOTH C1 and C2a (C2b impossible: Xenium lacks Ig probes, so the rule reduces to CosMx),
with BH q < 0.05 in at least one of them, AND the same sign holds for the label and highIg definitions in both
contrasts and for the unthinned (observed) counts. dom_IgG and dom_IgA1 (opposite sign) are supporting.
Outputs: iso_units.csv, iso_tests.csv

ADDED AFTER THE FIRST RUN (post hoc, does not change the rule or its verdict): in the healthy reference, 4,564 of
9,894 marker-defined plasma cells carry the Insitutype label 'B' and are IgG-rich (IgG share 0.91), whereas label-defined
plasma cells are 95% IgA. To separate lamina-propria plasma cells from Ig-high cells in lymphoid aggregates / Peyer's
patches, two extra definitions use the full B_ibd label caches: local lymphoid fraction = share of B + T/NK labelled
cells among all other cells within 30 um.
  markerLP    marker-defined AND lymphoid fraction < 0.5 (outside lymphoid aggregates)
  markerAgg   marker-defined AND lymphoid fraction >= 0.5 (inside aggregates; descriptive)
"""
import os
import numpy as np, pandas as pd
from scipy import stats
from scipy.special import logit

HERE = os.path.dirname(os.path.abspath(__file__))
HC = ["IGHA1", "IGHG", "IGHM", "IGHD"]
ALL = HC + ["IGKC", "JCHAIN"]
DS = ["C1_CosMx6K", "H_CosMx1K", "C2_CosMx1K", "C2_CosMx6K"]
MIN_PC, NREP = 20, 5
rng = np.random.default_rng(1)


def strict_dom(X):
    """index of strict max per row; -1 if all zero or tie"""
    mx = X.max(1)
    n_at_max = (X == mx[:, None]).sum(1)
    d = X.argmax(1)
    d[(mx == 0) | (n_at_max > 1)] = -1
    return d


def unit_metrics(df, X, lib, version):
    """df: cells (meta), X: counts for HC+IGKC+JCHAIN (+IGHG1, IGHG2 last two cols, NaN on 6K)"""
    ig = X[:, :6].sum(1)
    defs = {"marker": (ig >= 10) & (ig / np.maximum(lib, 1) >= 0.3),
            "label": (df.ct_major.to_numpy() == "Plasma") & (X[:, :4].sum(1) >= 1)}
    defs["highIg"] = defs["marker"] & (X[:, :4].sum(1) >= 10)
    if "lymph_frac" in df:
        defs["markerLP"] = defs["marker"] & (df.lymph_frac.to_numpy() < 0.5)
        defs["markerAgg"] = defs["marker"] & (df.lymph_frac.to_numpy() >= 0.5)
    out = []
    for d, m0 in defs.items():
        for u, ix in df.groupby(["dataset", "unit"]).indices.items():
            m = np.zeros(len(df), bool); m[ix] = True; m &= m0
            H = X[m][:, :4]
            dom = strict_dom(H)
            called = dom >= 0
            a, g = H[:, 0].sum(), H[:, 1].sum()
            r = dict(dataset=u[0], unit=u[1], definition=d, version=version, n_pc=int(m.sum()), n_called=int(called.sum()),
                     igg_share=g / (a + g) if a + g > 0 else np.nan,
                     dom_IgA1=(dom[called] == 0).mean() if called.any() else np.nan,
                     dom_IgG=(dom[called] == 1).mean() if called.any() else np.nan,
                     dom_IgM=(dom[called] == 2).mean() if called.any() else np.nan)
            if not np.isnan(X[ix[0], 6]):
                H5 = np.column_stack([X[m][:, 0], X[m][:, 6], X[m][:, 7], X[m][:, 2], X[m][:, 3]])
                d5 = strict_dom(H5)
                r["dom_IgG1"] = (d5[d5 >= 0] == 1).mean() if (d5 >= 0).any() else np.nan
            out.append(r)
    return out


ig = pd.read_parquet(f"{HERE}/ig_cells.parquet")
ig = ig[ig.dataset.isin(DS)].reset_index(drop=True)
# local lymphoid fraction (B + T/NK among other cells within 30 um) from the full label caches (post hoc, see docstring)
from scipy.spatial import cKDTree
CACHE = os.path.join(os.path.dirname(HERE), "cache")
ig["lymph_frac"] = np.nan
for ds, cname, secmap in (("C1_CosMx6K", "C1_CosMx6K", lambda s: s), ("H_CosMx1K", "SAHA_H_CosMx1K", lambda s: s),
                          ("C2_CosMx1K", "C2_CosMx1K", lambda s: "C2_CosMx1K_" + s.split("_")[-1])):
    c = pd.read_parquet(f"{CACHE}/{cname}.parquet", columns=["section", "x_um", "y_um", "ct_major"])
    c["sec2"] = c.section.map(secmap)
    for sec, s_ in c.groupby("sec2"):
        ix = np.flatnonzero((ig.dataset == ds).to_numpy() & (ig.section == sec).to_numpy())
        if not len(ix):
            continue
        xy = s_[["x_um", "y_um"]].to_numpy(float); ly = s_.ct_major.isin(["B", "T/NK"]).to_numpy()
        t_all, t_ly = cKDTree(xy), cKDTree(xy[ly])
        q = ig.iloc[ix][["x_um", "y_um"]].to_numpy(float)
        n_all = t_all.query_ball_point(q, 30, return_length=True) - 1   # minus self
        n_ly = t_ly.query_ball_point(q, 30, return_length=True) - ig.iloc[ix].ct_major.isin(["B", "T/NK"]).to_numpy()
        ig.loc[ig.index[ix], "lymph_frac"] = n_ly / np.maximum(n_all, 1)
print("lymph_frac computed:", ig.groupby("dataset").lymph_frac.apply(lambda v: v.notna().mean()).round(3).to_dict())
X = ig[ALL + ["IGHG1", "IGHG2"]].to_numpy(float)
lib = ig.nCount.to_numpy(float)
med = ig[ig.ct_major == "Plasma"].groupby("dataset").nCount.median()
T = float(med.min())
print("median nCount of label-defined plasma cells:", med.round(0).to_dict(), "-> common depth T =", T)

rows = unit_metrics(ig, X, lib, "obs")
p = np.minimum(1, T / np.maximum(lib, 1))
reps = []
for k in range(NREP):
    Xt = X.copy()
    finite = ~np.isnan(X)
    Xt[finite] = rng.binomial(X[finite].astype(int), np.broadcast_to(p[:, None], X.shape)[finite])
    # keep IGHG = IGHG1 + IGHG2 consistent on 1K after thinning
    on1k = ~np.isnan(X[:, 6])
    Xt[on1k, 1] = Xt[on1k, 6] + Xt[on1k, 7]
    reps.append(pd.DataFrame(unit_metrics(ig, Xt, lib * p, "thin")))
rows = pd.DataFrame(rows)
thin = pd.concat(reps).groupby(["dataset", "unit", "definition", "version"], as_index=False).mean(numeric_only=True)
U = pd.concat([rows, thin], ignore_index=True)
meta = ig.groupby(["dataset", "unit"], as_index=False).agg(tissue=("tissue", "first"), state=("state", "first"))
U = U.merge(meta, on=["dataset", "unit"])
U.to_csv(f"{HERE}/iso_units.csv", index=False)

READ = ["igg_share", "dom_IgG", "dom_IgA1", "dom_IgM"]


def tval(v, metric):
    return logit(np.clip(v, 1e-3, 1 - 1e-3)) if metric == "igg_share" else v


def mwu(a, b):
    return stats.mannwhitneyu(a, b, alternative="two-sided", method="exact").pvalue if len(a) and len(b) else np.nan


def contrasts(U):
    out = []
    for (d, v), s in U[U.n_pc >= MIN_PC].groupby(["definition", "version"]):
        for metric in READ:
            s2 = s.dropna(subset=[metric]).copy()
            s2["t"] = tval(s2[metric], metric)
            # C1
            a, b = s2[s2.dataset == "C1_CosMx6K"], s2[s2.dataset == "H_CosMx1K"]
            out.append(dict(contrast="C1 cohort1 vs healthy", definition=d, version=v, metric=metric, n=f"{len(a)} v {len(b)}",
                            mean_case=a[metric].mean(), mean_ref=b[metric].mean(), effect=a.t.mean() - b.t.mean(), p=mwu(a.t, b.t)))
            # C2a tissue-centred
            c = s2[s2.dataset == "C2_CosMx1K"].copy()
            c["tc"] = c.t - c.groupby("tissue").t.transform("mean")
            a, b = c[c.state == "Inflamed"], c[c.state == "Non-inflamed"]
            out.append(dict(contrast="C2a cohort2 1K INF vs NI (tissue-centred)", definition=d, version=v, metric=metric,
                            n=f"{len(a)} v {len(b)}", mean_case=a[metric].mean(), mean_ref=b[metric].mean(),
                            effect=a.tc.mean() - b.tc.mean(), p=mwu(a.tc, b.tc)))
            for tis in ("Rectum", "Ileum"):
                a2, b2 = a[a.tissue == tis], b[b.tissue == tis]
                out.append(dict(contrast=f"C2a-{tis} cohort2 1K INF vs NI", definition=d, version=v, metric=metric,
                                n=f"{len(a2)} v {len(b2)}", mean_case=a2[metric].mean(), mean_ref=b2[metric].mean(),
                                effect=a2.t.mean() - b2.t.mean(), p=mwu(a2.t, b2.t)))
            # S1 cohort 2 ileum vs healthy ileum, same panel
            a, b = c[c.tissue == "Ileum"], s2[s2.dataset == "H_CosMx1K"]
            out.append(dict(contrast="S1 cohort2 ileum (1K) vs healthy (1K)", definition=d, version=v, metric=metric,
                            n=f"{len(a)} v {len(b)}", mean_case=a[metric].mean(), mean_ref=b[metric].mean(),
                            effect=a.t.mean() - b.t.mean(), p=mwu(a.t, b.t)))
    t = pd.DataFrame(out)
    t["q"] = np.nan
    for k, g in t.groupby(["contrast", "definition", "version"]):
        ok = g.p.notna()
        if ok.any():
            t.loc[g.index[ok], "q"] = stats.false_discovery_control(g.p[ok], method="bh")
    return t


T_ = contrasts(U)
T_.to_csv(f"{HERE}/iso_tests.csv", index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("\nplasma cells per dataset (marker, thinned):", U[(U.definition == "marker") & (U.version == "thin")].groupby("dataset").n_pc.sum().round(0).to_dict())
show = U[(U.version == "thin")].pivot_table(index=["dataset", "tissue", "state", "unit"], columns="definition",
                                              values=["n_pc", "igg_share"]).round(3)
print(show.to_string())
print("\nC2 CosMx 6K descriptive (thin):")
print(U[(U.dataset == "C2_CosMx6K") & (U.version == "thin")][["unit", "state", "definition", "n_pc", "igg_share", "dom_IgA1", "dom_IgG", "dom_IgM"]].round(3).to_string(index=False))
print()
within = T_.contrast.str.startswith("C2a-")
print(T_[~within & (T_.metric.isin(["igg_share", "dom_IgG", "dom_IgA1"]))].round(4).to_string(index=False))
print()
print(T_[within & (T_.version == "thin") & (T_.metric == "igg_share")].round(4).to_string(index=False))

# replication verdict
prim = T_[(T_.metric == "igg_share")]
g = lambda c, d, v: prim[(prim.contrast.str.startswith(c + " ")) & (prim.definition == d) & (prim.version == v)].iloc[0]
c1, c2 = g("C1", "marker", "thin"), g("C2a", "marker", "thin")
same = all(g(c, d, v).effect > 0 for c in ("C1", "C2a") for d, v in [("marker", "thin"), ("label", "thin"), ("highIg", "thin"), ("marker", "obs")])
print(f"\nRULE: C1 effect {c1.effect:+.3f} q {c1.q:.3g}; C2a effect {c2.effect:+.3f} q {c2.q:.3g}; "
      f"all definitions/versions positive in both: {same}; any q<0.05: {min(c1.q, c2.q) < 0.05}")
print("REPLICATES" if (c1.effect > 0 and c2.effect > 0 and min(c1.q, c2.q) < 0.05 and same) else "DOES NOT REPLICATE")

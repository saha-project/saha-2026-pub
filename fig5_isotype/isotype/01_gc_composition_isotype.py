"""R5: LN-GC vs APE-GC composition, Bray-Curtis, and composition-controlled isotype fractions.

Input (read-only):
  Data/preprocessed/adata_combined_appendix_lymph_node.h5ad   (LN_A1_3 + APE_A9_3; one donor per organ)
  Analysis/Cross-organ/outputs/gc_obs_assignments.csv         (DBSCAN GC calls, 7 LN GCs, 2 APE GCs)
Fig 3i/3k used the focus pair LN-GC4 vs APE-GC2 (compare_gc4_gc2_*, heatmap_bcells_extended.py, validate_schematic.py).

Outputs: ../tables/*.csv, ../figures/fig_C1_*.{png,pdf}
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial.distance import braycurtis
import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(f"{SAHA_DATA_DIR}/2025_SAHA")
OUT = ROOT / "Analysis/Cell_Resource_2026/C_gc"
T, F = OUT / "tables", OUT / "figures"
ISO = ["IGHA1", "IGHG1", "IGHG2", "IGHM", "IGHD"]
FOCUS = {"LN": "LN-GC4", "APE": "APE-GC2"}
FIG3I_TYPES = ["GCBC", "NBC/MBC", "FDC", "PC"]
rng = np.random.default_rng(0)

a = ad.read_h5ad(ROOT / "Data/preprocessed/adata_combined_appendix_lymph_node.h5ad")
gc = pd.read_csv(ROOT / "Analysis/Cross-organ/outputs/gc_obs_assignments.csv", index_col=0)
gc.index = gc.index.astype(str)
assert (gc.index == a.obs_names).all()
obs = pd.DataFrame({
    "organ": a.obs["SAHA_organcode"].astype(str).values,
    "donor": a.obs["SAHA_Sample"].astype(str).values,
    "ct": a.obs["cell_types_insitutype"].astype(str).values,
    "gc_id": gc["gc_id"].values,
    "gc_member": gc["gc_member"].fillna(False).astype(bool).values,
}, index=a.obs_names)
R = a.layers["raw"]
R = R.tocsc() if sp.issparse(R) else sp.csc_matrix(R)
tot = np.asarray(R.sum(1)).ravel()
iso_raw = pd.DataFrame({g: R[:, a.var_names.get_loc(g)].toarray().ravel() for g in ISO}, index=a.obs_names)
obs["total_counts"] = tot

# ---------------- 1. Composition ----------------
def comp(df, key):
    c = pd.crosstab(df[key], df["ct"])
    return c, c.div(c.sum(1), axis=0)

rows = []
for label, sub in [
    ("all_cells_in_object", obs),
    ("gc_member_all_GCs", obs[obs.gc_member]),
    ("focus_GC_all_types(Fig3k)", obs[obs.gc_id.isin(FOCUS.values())]),
    ("focus_GC_4types(Fig3i)", obs[obs.gc_id.isin(FOCUS.values()) & obs.ct.isin(FIG3I_TYPES)]),
]:
    c, f = comp(sub, "organ")
    for org in c.index:
        for ct in c.columns:
            rows.append(dict(scope=label, unit=org, donor=sub[sub.organ == org].donor.iloc[0],
                             cell_type=ct, n=int(c.loc[org, ct]), n_total=int(c.loc[org].sum()),
                             frac=float(f.loc[org, ct])))
cg, fg = comp(obs[obs.gc_member], "gc_id")
for g in cg.index:
    for ct in cg.columns:
        rows.append(dict(scope="per_GC", unit=g, donor=obs[obs.gc_id == g].donor.iloc[0], cell_type=ct,
                         n=int(cg.loc[g, ct]), n_total=int(cg.loc[g].sum()), frac=float(fg.loc[g, ct])))
compdf = pd.DataFrame(rows)
compdf.to_csv(T / "C1_gc_composition.csv", index=False)

# Bray-Curtis on fractions, with and without PC (renormalised)
def bc(fa, fb, drop=()):
    fa, fb = fa.drop(list(drop), errors="ignore"), fb.drop(list(drop), errors="ignore")
    return braycurtis(fa / fa.sum(), fb / fb.sum())

bcrows = []
for scope in ["all_cells_in_object", "gc_member_all_GCs", "focus_GC_all_types(Fig3k)", "focus_GC_4types(Fig3i)"]:
    p = compdf[compdf.scope == scope].pivot(index="unit", columns="cell_type", values="frac").fillna(0)
    for drop, lab in [((), "with_PC"), (("PC",), "without_PC")]:
        bcrows.append(dict(scope=scope, pc=lab, bray_curtis=bc(p.loc["LN"], p.loc["APE"], drop)))
# per-GC pairwise: within-LN vs LN-APE
pg = compdf[compdf.scope == "per_GC"].pivot(index="unit", columns="cell_type", values="frac").fillna(0)
for drop, lab in [((), "with_PC"), (("PC",), "without_PC")]:
    w, b = [], []
    ids = list(pg.index)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            d = bc(pg.loc[ids[i]], pg.loc[ids[j]], drop)
            same = ids[i][:2] == ids[j][:2]
            (w if same and ids[i].startswith("LN") else b if not same else []).append(d)
    bcrows.append(dict(scope="per_GC_pairs_within_LN(21)", pc=lab, bray_curtis=float(np.mean(w))))
    bcrows.append(dict(scope="per_GC_pairs_LN_vs_APE(14)", pc=lab, bray_curtis=float(np.mean(b))))
    bcrows.append(dict(scope="APE-GC1_vs_APE-GC2", pc=lab, bray_curtis=bc(pg.loc["APE-GC1"], pg.loc["APE-GC2"], drop)))
bcdf = pd.DataFrame(bcrows)
bcdf.to_csv(T / "C1_bray_curtis.csv", index=False)
print(bcdf.to_string())

# ---------------- 2. Isotype fractions within cell types ----------------
def pct_pos(mask):
    return {g: float((iso_raw.loc[mask, g] > 0).mean()) if mask.sum() else np.nan for g in ISO}

def dominant(mask):
    x = iso_raw.loc[mask]
    pos = x.sum(1) > 0
    dom = x[pos].idxmax(1)
    return {f"dom_{g}": float((dom == g).mean()) if pos.sum() else np.nan for g in ISO} | {"n_IGHpos": int(pos.sum())}

irows = []
scopes = {
    "focus_GC(Fig3k)": lambda o: obs.gc_id == FOCUS[o],
    "all_GCs_pooled": lambda o: obs.gc_member & (obs.organ == o),
}
for sname, smask in scopes.items():
    for o in ["LN", "APE"]:
        base = smask(o)
        for ctl, ctm in [("all_types", base), ("PC", base & (obs.ct == "PC")), ("GCBC", base & (obs.ct == "GCBC")),
                         ("NBC/MBC", base & (obs.ct == "NBC/MBC")), ("non_PC", base & (obs.ct != "PC"))]:
            irows.append(dict(scope=sname, organ=o, cell_type=ctl, n=int(ctm.sum()),
                              median_total_counts=float(np.median(tot[ctm.values])) if ctm.sum() else np.nan,
                              **pct_pos(ctm), **dominant(ctm)))
for g in sorted(obs.gc_id.dropna().unique()):
    for ctl in ["PC", "GCBC", "all_types"]:
        m = (obs.gc_id == g) & obs.gc_member & ((obs.ct == ctl) if ctl != "all_types" else True)
        irows.append(dict(scope="per_GC", organ=g, cell_type=ctl, n=int(m.sum()),
                          median_total_counts=float(np.median(tot[m.values])), **pct_pos(m), **dominant(m)))
iso = pd.DataFrame(irows)

# composition-standardised (direct standardisation): APE per-type rates weighted by LN composition, and vice versa
for sname, smask in scopes.items():
    m = {o: smask(o) for o in ["LN", "APE"]}
    w = {o: obs.loc[m[o], "ct"].value_counts(normalize=True) for o in m}
    rate = {o: pd.DataFrame({ct: pct_pos(m[o] & (obs.ct == ct)) for ct in w[o].index}).T for o in m}
    for src, tgt in [("APE", "LN"), ("LN", "APE")]:
        cts = [c for c in w[tgt].index if c in rate[src].index and (m[src] & (obs.ct == c)).sum() >= 10]
        ww = w[tgt][cts] / w[tgt][cts].sum()
        std = (rate[src].loc[cts].mul(ww, axis=0)).sum()
        iso = pd.concat([iso, pd.DataFrame([dict(scope=sname, organ=src, cell_type=f"standardised_to_{tgt}_composition",
                                                 n=int(m[src].sum()), **std.to_dict())])])

# depth control: binomial thinning of APE counts to LN median depth (APE cells ~2-3x deeper)
for sname, smask in scopes.items():
    ln_m, ape_m = smask("LN"), smask("APE")
    p = np.median(tot[ln_m.values]) / np.median(tot[ape_m.values])
    for ctl in ["all_types", "PC", "GCBC"]:
        m = ape_m & ((obs.ct == ctl) if ctl != "all_types" else True)
        reps = []
        for _ in range(20):
            thinned = {g: rng.binomial(iso_raw.loc[m, g].values.astype(int), p) for g in ISO}
            reps.append({g: float((thinned[g] > 0).mean()) for g in ISO})
        r = pd.DataFrame(reps).mean()
        iso = pd.concat([iso, pd.DataFrame([dict(scope=sname, organ="APE", cell_type=f"{ctl}_thinned_to_LN_depth(p={p:.2f})",
                                                 n=int(m.sum()), **r.to_dict())])])
iso.to_csv(T / "C2_isotype_fractions_LN_vs_APE.csv", index=False)
pd.set_option("display.width", 250)
print(iso[iso.scope != "per_GC"].round(3).to_string())
print(iso[iso.scope == "per_GC"].round(3).to_string())

# ---------------- figure ----------------
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
pal = {"LN": "#2A6365", "APE": "#8B0000"}
sub = iso[iso.scope == "focus_GC(Fig3k)"]
for ax, ctl in zip(axes, ["all_types", "PC", "GCBC", "NBC/MBC"]):
    x = np.arange(len(ISO))
    for i, o in enumerate(["LN", "APE"]):
        r = sub[(sub.organ == o) & (sub.cell_type == ctl)].iloc[0]
        ax.bar(x + (i - .5) * .38, [100 * r[g] for g in ISO], .38, color=pal[o], label=f"{o} (n={r.n})")
    if ctl != "all_types":
        r = sub[(sub.organ == "APE") & (sub.cell_type.str.startswith(f"{ctl}_thinned"))]
        if len(r):
            ax.scatter(x + .19, [100 * r.iloc[0][g] for g in ISO], marker="_", s=120, color="k", zorder=3,
                       label="APE thinned to LN depth")
    ax.set_xticks(x, ISO, rotation=45); ax.set_ylim(0, 100); ax.set_title(f"{ctl} in focus GC")
    ax.set_ylabel("% cells with raw count > 0"); ax.legend(fontsize=6, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Isotype detection by cell type: LN-GC4 (LN_A1_3) vs APE-GC2 (APE_A9_3)", fontsize=10)
fig.tight_layout()
for ext in ["png", "pdf"]:
    fig.savefig(F / f"fig_C1_isotype_within_celltype.{ext}", dpi=300, bbox_inches="tight")

fig, ax = plt.subplots(figsize=(7, 3.6))
p = compdf[compdf.scope == "per_GC"].pivot(index="unit", columns="cell_type", values="frac").fillna(0)
order = ["GCBC", "NBC/MBC", "PC", "FDC", "TC_CD4", "TC_CD8", "macro", "ILC"]
p = p[order + [c for c in p.columns if c not in order]]
p.plot.bar(stacked=True, ax=ax, width=.85, colormap="tab20")
ax.set_ylabel("fraction of GC-member cells"); ax.legend(fontsize=6, ncol=2, bbox_to_anchor=(1, 1), frameon=False)
ax.set_title("Per-GC composition (one donor per organ)")
fig.tight_layout()
for ext in ["png", "pdf"]:
    fig.savefig(F / f"fig_C1_per_gc_composition.{ext}", dpi=300, bbox_inches="tight")

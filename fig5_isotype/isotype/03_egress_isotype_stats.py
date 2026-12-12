"""Stats + figures on the Cayuga outputs (../cayuga/out/*.csv) for R2 (egress robustness), Fig 3e (pure-IgG) and
the multi-donor LN-vs-APE plasma-cell isotype check (R5)."""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as st
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = Path(f"{SAHA_DATA_DIR}/analysis/C_gc")
IN, T, F = C / "cayuga/out", C / "tables", C / "figures"
ORIG = Path(f"{SAHA_DATA_DIR}/2025_SAHA/Analysis/Across-GI/ig_validation")
POS = {"LP-distal": 0, "GALT-edge": 1, "GALT-interior": 2}
ORG = ["APE", "ILE", "COL"]
COL = {"APE": "#3D8B8B", "ILE": "#8B3A3A", "COL": "#1B3A5C", "LN": "#2A6365"}
VARS = ["original", "LOO_noCXCR4", "LOO_noCXCR5", "LOO_noGPR183", "extended", "extended_noSELL_CCR7",
        "CXCR4_only", "KLF2_only"]

eg = pd.read_csv(IN / "egress_per_unit_niche.csv")
eg["x"] = eg.niche.map(POS)

# --- reproduction check vs published per-unit table ---
o = pd.read_csv(ORIG / "plasma_egress_per_unit_niche.csv")
mine = eg[eg["mask"] == "IGHpos(original)"][["unit_id", "niche", "n", "original"]]
chk = o.merge(mine, on=["unit_id", "niche"], how="outer", indicator=True)
chk.to_csv(T / "C3_reproduction_check_vs_published.csv", index=False)
both = chk[chk._merge == "both"].dropna(subset=["mean_egress", "original"])
print("reproduction: units published", o.unit_id.nunique(), "mine", mine.unit_id.nunique(),
      "matched rows", len(both), "r(egress)=", round(np.corrcoef(both.mean_egress, both.original)[0, 1], 3),
      "median n ratio", round((both.n / both.n_igh_in_niche).median(), 3))


def stats_block(d, val, level):
    """d: rows unit x niche for one organ. level='unit' or 'donor' (average units within donor)."""
    d = d.dropna(subset=[val])
    if level == "donor":
        d = d.groupby(["sample", "niche", "x"], as_index=False)[val].mean()
        key = "sample"
    else:
        key = "unit_id"
    if d[key].nunique() < 3:
        return {}
    r = st.linregress(d.x, d[val])
    p = d.pivot_table(index=key, columns="niche", values=val)
    delta = (p["GALT-interior"] - p["LP-distal"]).dropna()
    w = st.wilcoxon(delta).pvalue if len(delta) >= 3 else np.nan
    return dict(n_points=len(d), n_units=d[key].nunique(), R2=r.rvalue ** 2, slope=r.slope, slope_p=r.pvalue,
                delta=delta.mean(), delta_wilcoxon_p=w, _delta=delta.values)


rows = []
for mask in eg["mask"].unique():
    for v in VARS:
        for level in ["unit", "donor"]:
            res = {og: stats_block(eg[(eg.organ == og) & (eg["mask"] == mask)], v, level) for og in ORG}
            for og in ORG:
                if not res[og]:
                    continue
                r = {k: val for k, val in res[og].items() if not k.startswith("_")}
                rows.append(dict(mask=mask, variant=v, level=level, organ=og, **r))
            # cross-organ MWU on per-unit / per-donor deltas
            for a_, b_ in [("APE", "ILE"), ("APE", "COL"), ("ILE", "COL")]:
                if res[a_] and res[b_]:
                    rows.append(dict(mask=mask, variant=v, level=level, organ=f"{a_}_vs_{b_}",
                                     delta=res[a_]["delta"] - res[b_]["delta"],
                                     delta_wilcoxon_p=st.mannwhitneyu(res[a_]["_delta"], res[b_]["_delta"]).pvalue))
S = pd.DataFrame(rows)
S.to_csv(T / "C3_egress_robustness_stats.csv", index=False)

# ordering summary
summ = []
for (mask, v, level), g in S[S.organ.isin(ORG)].groupby(["mask", "variant", "level"]):
    g = g.set_index("organ")
    if not set(ORG) <= set(g.index):
        continue
    summ.append(dict(mask=mask, variant=v, level=level,
                     **{f"{og}_{k}": g.loc[og, k] for og in ORG for k in ["R2", "slope_p", "delta", "n_points"]},
                     order_delta_APE_gt_ILE_gt_COL=bool(g.loc["APE", "delta"] > g.loc["ILE", "delta"] > g.loc["COL", "delta"]),
                     order_R2_APE_gt_ILE_gt_COL=bool(g.loc["APE", "R2"] > g.loc["ILE", "R2"] > g.loc["COL", "R2"])))
summ = pd.DataFrame(summ)
pv = S[~S.organ.isin(ORG)].pivot_table(index=["mask", "variant", "level"], columns="organ", values="delta_wilcoxon_p").add_prefix("MWU_p_")
summ = summ.merge(pv.reset_index(), on=["mask", "variant", "level"], how="left")
summ.to_csv(T / "C3_egress_robustness_summary.csv", index=False)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
print(summ.round(4).to_string())

# composition of IGH+ cells by niche (is the gradient a PC-vs-B composition shift?)
comp = eg[eg["mask"] == "IGHpos(original)"].groupby(["organ", "niche"]).frac_PC_label_among_IGHpos.agg(["mean", "std", "count"])
comp.to_csv(T / "C3_PC_fraction_among_IGHpos_by_niche.csv")
print(comp)

# figure: per-variant niche profiles, unit level
masks = ["IGHpos(original)", "IGHpos_PC_label", "IGHpos_nonPC"]
vshow = ["original", "LOO_noCXCR4", "LOO_noCXCR5", "LOO_noGPR183", "extended", "extended_noSELL_CCR7"]
fig, axes = plt.subplots(len(masks), len(vshow), figsize=(18, 8), sharex=True)
for i, mk in enumerate(masks):
    for j, v in enumerate(vshow):
        ax = axes[i, j]
        for og in ORG:
            g = eg[(eg.organ == og) & (eg["mask"] == mk)].groupby("x")[v]
            m, se = g.mean(), g.sem()
            ax.errorbar(m.index, m.values, yerr=se.values, color=COL[og], marker="o", label=og, capsize=2)
        r = summ[(summ["mask"] == mk) & (summ.variant == v) & (summ.level == "unit")]
        if len(r):
            r = r.iloc[0]
            ax.text(0.02, 0.98, "\n".join(f"{og} R²={r[f'{og}_R2']:.2f} Δ={r[f'{og}_delta']:.2f}" for og in ORG),
                    transform=ax.transAxes, va="top", fontsize=6)
        ax.set_xticks([0, 1, 2], ["LP-d", "edge", "interior"], fontsize=7)
        if i == 0: ax.set_title(v, fontsize=8)
        if j == 0: ax.set_ylabel(mk, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
axes[0, 0].legend(fontsize=6, frameon=False, loc="lower right")
fig.suptitle("Egress-score robustness (mean ± SEM over units; S1PR1/S1PR2 absent from panel)", fontsize=10)
fig.tight_layout()
for ext in ["png", "pdf"]:
    fig.savefig(F / f"fig_C3_egress_robustness.{ext}", dpi=300, bbox_inches="tight")

# ---------------- pure IgG (Fig 3e) ----------------
iso = pd.read_csv(IN / "isotype_per_unit_niche.csv")
gi = iso[iso.niche == "GALT-interior"]
prow = []
for mk, g in gi.groupby("mask"):
    for level in ["unit", "donor"]:
        gg = g if level == "unit" else g.groupby(["organ", "sample"], as_index=False)[["frac_pure_igg", "frac_dom_IgG"]].mean()
        for metric in ["frac_pure_igg", "frac_dom_IgG"]:
            vals = {og: gg[gg.organ == og][metric].dropna().values for og in ORG}
            ps = [st.mannwhitneyu(vals[a_], vals[b_]).pvalue if min(len(vals[a_]), len(vals[b_])) >= 2 else np.nan
                  for a_, b_ in [("APE", "ILE"), ("APE", "COL"), ("ILE", "COL")]]
            q = multipletests(np.nan_to_num(ps, nan=1), method="fdr_bh")[1]
            prow.append(dict(mask=mk, level=level, metric=metric,
                             **{f"{og}_median": np.median(vals[og]) if len(vals[og]) else np.nan for og in ORG},
                             **{f"{og}_n": len(vals[og]) for og in ORG},
                             **{f"{og}_n_cells": int(g[g.organ == og].n_IgG_or_IgA_pos.sum()) for og in ORG},
                             p_APE_ILE=ps[0], p_APE_COL=ps[1], p_ILE_COL=ps[2],
                             q_APE_ILE=q[0], q_APE_COL=q[1], q_ILE_COL=q[2]))
P = pd.DataFrame(prow)
P.to_csv(T / "C4_pure_igg_galt_interior.csv", index=False)
print(P.round(4).to_string())

# ---------------- LN vs APE plasma cells, per donor (whole section) ----------------
pc = pd.read_csv(IN / "pc_isotype_per_unit.csv")
ISO = ["IGHA1", "IGHG1", "IGHG2", "IGHM", "IGHD"]
cols = [f"pos_{g}" for g in ISO] + [f"dom_{g}" for g in ISO]
pc = pc[pc.n >= 20]
don = pc.groupby(["organ", "sample", "mask"]).apply(
    lambda d: pd.Series({**{c: np.average(d[c], weights=d.n) for c in cols}, "n": d.n.sum(),
                         "median_lib": np.average(d.median_lib, weights=d.n)})).reset_index()
don.to_csv(T / "C2b_pc_isotype_per_donor_all_organs.csv", index=False)
trow = []
for mk in ["PC_label", "PC_marker"]:
    for c in cols + ["median_lib"]:
        v = {og: don[(don.organ == og) & (don["mask"] == mk)][c].values for og in ["LN", "APE", "ILE", "COL"]}
        trow.append(dict(mask=mk, metric=c, **{f"{og}_mean": v[og].mean() for og in v},
                         **{f"{og}_range": f"{v[og].min():.2f}-{v[og].max():.2f}" for og in v},
                         **{f"{og}_n_donors": len(v[og]) for og in v},
                         p_LN_vs_APE=st.mannwhitneyu(v["LN"], v["APE"]).pvalue))
TT = pd.DataFrame(trow)
TT.to_csv(T / "C2b_pc_isotype_LN_vs_APE_donor_tests.csv", index=False)
print(TT.round(4).to_string())

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, mk in zip(axes, ["PC_label", "PC_marker"]):
    for k, c in enumerate(["pos_IGHA1", "pos_IGHG1", "dom_IGHA1", "dom_IGHG1", "dom_IGHM"]):
        for i, og in enumerate(["LN", "APE", "ILE", "COL"]):
            v = don[(don.organ == og) & (don["mask"] == mk)][c]
            ax.scatter(np.full(len(v), k + (i - 1.5) * 0.18), v, color=COL[og], s=14, label=og if k == 0 else None)
    ax.set_xticks(range(5), ["IGHA1>0", "IGHG1>0", "IgA1-dom", "IgG1-dom", "IgM-dom"], fontsize=8)
    ax.set_ylim(0, 1); ax.set_title(f"Plasma cells per donor ({mk}), whole section", fontsize=9)
    ax.set_ylabel("fraction of plasma cells"); ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(fontsize=7, frameon=False)
fig.tight_layout()
for ext in ["png", "pdf"]:
    fig.savefig(F / f"fig_C2b_pc_isotype_per_donor.{ext}", dpi=300, bbox_inches="tight")

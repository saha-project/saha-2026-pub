"""Draft main figure: CosMx vs Xenium on shared donor cores. Reads ../source_data, writes ../figure/."""
import os
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from scipy.stats import spearmanr

D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
COHORT = sys.argv[1] if len(sys.argv) > 1 else "saha"
TITLE = {"saha": "SAHA healthy multi-organ TMAs", "dulai": "Dulai IBD blocks (replication)", "all": "all shared cores"}[COHORT]
S, F = f"{D}/source_data/{COHORT}", f"{D}/figure"
os.makedirs(F, exist_ok=True)
mpl.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
                     "legend.fontsize": 6.5, "legend.frameon": False})
COS, XEN, CROSS, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#222222", "#8a8a85", "#e1e0d9"
ORGANS = ["appendix", "ileum", "rectum", "pancreas", "prostate"]

pairs = pd.read_csv(f"{S}/1_panel_pairs.csv")
meas = pd.read_csv(f"{S}/1_measurements.csv")
rho = pd.read_csv(f"{S}/2_core_spearman.csv")
runp = pd.read_csv(f"{S}/2_runpair_spearman.csv")
gl = pd.read_csv(f"{S}/2_gene_core_lfc.csv")
gc = pd.read_csv(f"{S}/2_gene_concordance.csv")
cid = pd.read_csv(f"{S}/2c_core_identity.csv")
sens = pd.read_csv(f"{S}/3_sensitivity_by_measurement.csv")
spec = pd.read_csv(f"{S}/4_specificity_by_measurement.csv")
vc = pd.read_csv(f"{S}/6_variance_components_per_gene.csv")
lt = pd.read_csv(f"{S}/5b_label_transfer_composition.csv") if os.path.exists(f"{S}/5b_label_transfer_composition.csv") else None

fig, axs = plt.subplots(3, 3, figsize=(7.2, 7.4))
axs = axs.ravel()
for i, a in enumerate(axs):
    a.text(-0.28, 1.12, "ABCDEFGHI"[i], transform=a.transAxes, fontsize=9, fontweight="bold", va="top")


def jitter(n, w=0.12, seed=0):
    return np.random.default_rng(seed).uniform(-w, w, n)


# A. design: shared cores per organ x panel pair
a = axs[0]
tab = pd.DataFrame({r.pair: pd.Series(dict(o.split(":") for o in r.organs.split(";"))).astype(int) for r in pairs.itertuples()}).reindex(ORGANS).fillna(0).astype(int)
a.imshow(np.log1p(tab.values), cmap="Blues", aspect="auto", vmin=0, vmax=np.log1p(20))
for (i, j), v in np.ndenumerate(tab.values):
    a.text(j, i, str(v) if v else "–", ha="center", va="center", color="white" if v > 8 else INK, fontsize=7)
a.set_xticks(range(tab.shape[1]), [f"{p}\n{g}" for p, g in zip(pairs.pair, pairs.n_shared_genes)], fontsize=5.5)
a.set_xlabel("panel pair / shared genes", fontsize=6)
a.set_yticks(range(len(ORGANS)), ORGANS)
a.tick_params(length=0); [s.set_visible(False) for s in a.spines.values()]
a.set_title(f"{TITLE}: {rho.donor_core.nunique()} cores")

# B. example core scatter
a = axs[1]
ex = rho[rho.pair == "1K∩377"].sort_values("spearman_rho").iloc[len(rho[rho.pair == "1K∩377"]) // 2]  # median core
d = gl[(gl.pair == "1K∩377") & (gl.donor_core == ex.donor_core)]
a.scatter(d.cosmx_lcpm, d.xenium_lcpm, s=8, color=CROSS, edgecolor="white", linewidth=0.3)
a.set_xlabel("CosMx log1p(CPM)"); a.set_ylabel("Xenium log1p(CPM)")
a.set_title(f"{ex.donor_core} ({ex.organ}), median core\nSpearman ρ = {ex.spearman_rho:.2f}, {len(d)} shared genes")

# C. per-core rho, cross vs within platform (1K∩377 run pairs)
a = axs[2]
rp = runp[runp.pair == "1K∩377"]
cats = [("Xenium vs Xenium", XEN), ("CosMx vs CosMx", COS), ("CosMx vs Xenium", CROSS)]
for i, (c, col) in enumerate(cats):
    v = rp[rp.comparison == c].groupby("donor_core").spearman_rho.mean()
    if v.empty:
        a.text(i, 0.5, "no\nreplicate\nruns", ha="center", fontsize=6, color=MUTED); continue
    a.scatter(i + jitter(len(v), seed=i), v, s=9, color=col, edgecolor="white", linewidth=0.3, zorder=3)
    a.hlines(v.median(), i - 0.28, i + 0.28, color=INK, lw=1.2, zorder=4)
    a.text(i, 1.04, f"{v.median():.2f}\nn={len(v)}", ha="center", va="bottom", fontsize=6)
a.set_xticks(range(3), ["Xenium\nrun vs run", "CosMx\nrun vs run", "CosMx vs\nXenium"])
a.set_ylim(-0.05, 1.18); a.set_ylabel("Spearman ρ, same core (1K∩377)")
a.set_title("Concordance per core", pad=14)

# D. core identity after per-gene centring within a TMA/cohort
a = axs[3]
kinds = [("Xenium run vs run", XEN), ("CosMx run vs run", COS), ("CosMx vs Xenium", CROSS)]
for i, (k, col) in enumerate(kinds):
    d = cid[cid.comparison == k]
    a.scatter(i - 0.15 + jitter(len(d), 0.06, i), d.matched_r, s=10, color=col, edgecolor="white", linewidth=0.3, zorder=3, label="same core" if i == 0 else None)
    a.scatter(i + 0.15 + jitter(len(d), 0.06, i + 5), d.unmatched_r, s=10, facecolor="white", edgecolor=col, linewidth=0.7, zorder=3, label="different core" if i == 0 else None)
a.axhline(0, color=GRID, lw=0.8, zorder=1)
a.set_xticks(range(3), ["Xenium\nrun vs run", "CosMx\nrun vs run", "CosMx vs\nXenium"])
a.set_ylabel("Pearson r of core-centred profiles")
a.set_title("Between-core differences replicate")
a.legend(loc="center right", handletextpad=0.2, borderaxespad=0.2)
cx = cid[cid.comparison == "CosMx vs Xenium"]
a.text(0.98, 0.98, f"cross-platform top-1 core ID\n{cx.top1_accuracy.mean():.2f} vs chance {cx.chance.mean():.2f}",
       transform=a.transAxes, ha="right", va="top", fontsize=6)

# E. per-gene platform bias
a = axs[4]
g = gc[gc.pair == "1K∩377"].copy()
g["mean_lcpm"] = (g.mean_cosmx_lcpm + g.mean_xenium_lcpm) / 2
off = g[~g.systematic_discordant.astype(bool)]
on = g[g.systematic_discordant.astype(bool)]
a.scatter(off.mean_lcpm, off.centred_log2_ratio, s=7, color=MUTED, edgecolor="white", linewidth=0.3)
a.scatter(on.mean_lcpm, on.centred_log2_ratio, s=10, color=[XEN if v > 0 else COS for v in on.centred_log2_ratio], edgecolor="white", linewidth=0.3)
for r in on.itertuples():
    a.annotate(r.gene, (r.mean_lcpm, r.centred_log2_ratio), fontsize=5.5, xytext=(2, 0), textcoords="offset points", va="center", color=INK)
a.axhline(0, color=GRID, lw=0.8, zorder=0)
for y in (-2, 2):
    a.axhline(y, color=GRID, lw=0.6, ls="--", zorder=0)
a.set_xlabel("Mean log1p(CPM), both platforms"); a.set_ylabel("log2 Xenium / CosMx (centred)")
a.set_title(f"Per-gene bias\n{len(on)}/{len(g)} genes systematically discordant")

# F. sensitivity: shared-gene transcripts per µm² and per cell, paired by core (1K∩377)
a = axs[5]
s1 = sens[sens.panel.isin(["1K", "377"])]
m = s1.groupby(["donor_core", "panel"]).agg(per_um2=("shared_counts_per_um2_1K_377", "mean"), per_cell=("mean_shared_counts_1K_377", "mean"),
                                             all_per_cell=("median_counts", "mean"), area=("median_area_um2", "mean")).unstack("panel")
metrics = [("all_per_cell", "all genes\nper cell (median)"), ("per_cell", "shared genes\nper cell"), ("per_um2", "shared genes\nper µm² ×100")]
for i, (col, lab) in enumerate(metrics):
    c, x = m[col]["1K"], m[col]["377"]
    if col == "per_um2":
        c, x = c * 100, x * 100
    for cv, xv in zip(c, x):
        a.plot([i - 0.18, i + 0.18], [cv, xv], color=GRID, lw=0.5, zorder=1)
    a.scatter(np.full(len(c), i - 0.18), c, s=7, color=COS, zorder=3, edgecolor="white", linewidth=0.3, label="CosMx 1K" if i == 0 else None)
    a.scatter(np.full(len(x), i + 0.18), x, s=7, color=XEN, zorder=3, edgecolor="white", linewidth=0.3, label="Xenium 377" if i == 0 else None)
    a.text(i, 1.3 * max(c.max(), x.max()), f"×{(x / c).median():.2f}", ha="center", fontsize=6)
a.set_yscale("log"); a.set_xticks(range(3), [l for _, l in metrics], fontsize=6)
a.set_ylabel("Transcripts"); a.set_title("Sensitivity\n(median Xenium/CosMx ratio)", pad=12)
a.legend(loc="lower left", handletextpad=0.1, borderaxespad=0.1)

# G. specificity: negative-probe rate per probe relative to mean gene probe
a = axs[6]
order = [("1K", COS, "CosMx\n1K"), ("6K", COS, "CosMx\n6K"), ("377", XEN, "Xenium\n377")]
for i, (p, col, lab) in enumerate(order):
    v = spec[spec.panel == p].groupby("donor_core").neg_to_gene_per_probe_ratio.mean().dropna()
    v = v[v > 0]
    if v.empty:
        a.text(i, 0.5, "no controls\nin store", ha="center", fontsize=6, color=MUTED, transform=a.get_xaxis_transform()); continue
    a.scatter(i + jitter(len(v), seed=i), v, s=8, color=col, edgecolor="white", linewidth=0.3, zorder=3)
    a.hlines(v.median(), i - 0.28, i + 0.28, color=INK, lw=1.2, zorder=4)
    a.text(i + 0.32, v.median(), f"{v.median():.1e}\nn={len(v)}", ha="left", va="center", fontsize=5.5)
a.set_yscale("log"); a.set_xticks(range(len(order)), [o[2] for o in order])
a.set_ylabel("Neg-probe counts per probe /\ngene counts per probe (in cells)")
a.set_title("Specificity (lower = cleaner)"); a.set_xlim(-0.5, 2.9)

# H. composition after uniform label transfer
a = axs[7]
if lt is not None:
    lt = lt[lt.group != "PANC_A1"]  # PANC classifier degenerate (balanced acc 0.17; ~all epithelial)
    a.plot([0, 0.7], [0, 0.7], color=GRID, lw=0.8, zorder=0)
    for grp, mk in zip(sorted(lt.group.unique()), "osD^"):
        d = lt[lt.group == grp]
        a.scatter(d.cosmx, d.xenium, s=8, marker=mk, color=CROSS, edgecolor="white", linewidth=0.3, label=grp.replace("_", " "))
    r = spearmanr(lt.cosmx, lt.xenium).correlation
    a.set_title(f"Cell-type fractions: CosMx label vs\nXenium transferred, ρ = {r:.2f} ({lt.donor_core.nunique()} cores)")
    a.legend(loc="upper left", handletextpad=0.1, borderaxespad=0.1)
else:
    a.text(0.5, 0.5, "label transfer pending", ha="center", transform=a.transAxes)
a.set_xlabel("CosMx fraction"); a.set_ylabel("Xenium fraction")

# I. variance components, per gene (1K∩377)
a = axs[8]
comps = [c for c in [("organ", "organ"), ("core_within_organ", "core | organ"), ("platform", "platform"), ("core_x_platform", "core × platform"), ("residual_run", "run (residual)")] if vc[c[0]].notna().any()]
cols = ["#86b6ef", COS, XEN, "#e87ba4", MUTED] if len(comps) == 5 else ["#86b6ef", COS, XEN, MUTED]
if len(comps) == 4:
    comps[-1] = ("residual_run", "core×platform\n+ residual")
bp = a.boxplot([vc[c] for c, _ in comps], vert=False, widths=0.55, patch_artist=True, showfliers=False,
               medianprops=dict(color=INK, lw=1), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
for patch, col in zip(bp["boxes"], cols):
    patch.set(facecolor=col, edgecolor=INK, linewidth=0.5, alpha=0.9)
a.set_yticks(range(1, len(comps) + 1), [l for _, l in comps]); a.invert_yaxis()
for i, (c, _) in enumerate(comps):
    a.text(1.0, i + 1, f"{vc[c].mean():.2f}", va="center", ha="right", fontsize=6)
a.set_xlim(0, 1.02); a.set_xlabel(f"Fraction of variance, per gene (n={len(vc)})")
a.set_title("Variance of log pseudobulk\n(mean at right)")

fig.tight_layout(w_pad=1.6, h_pad=1.8)
for ext in ("png", "pdf"):
    fig.savefig(f"{F}/Fig2_platform_comparison_{COHORT}_draft.{ext}", dpi=300)
print("saved")

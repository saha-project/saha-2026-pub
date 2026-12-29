"""Depth-tier benchmark, supplementary figure (Figure S10 of the clean draft; 2026-11-22).

A  per-cell r as a share of the noise ceiling, per task and model
B  per-type F1, H&E cell crop vs surroundings only (UNI2-h 56 um, balanced)
C  H&E encoders and crop sizes (unweighted logistic regression; first-pass run 05)
D  RNA -> protein, per-marker per-cell r by baseline (* cell-type mean uses test-slide labels: a reference, not a model)
E  RNA -> protein, per-marker r in the two training directions
F  H&E -> expression, per-gene r against its noise ceiling
Output: figures/benchmark_supp_draft.{png,pdf}
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.lines import Line2D

H = Path(SAHA_DATA_DIR, "analysis/I_depth_benchmark")
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1f1f1e", "#6b6a63", "#e4e3dd"
plt.rcParams.update({"font.family": "Arial", "font.size": 6.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.labelsize": 6, "ytick.labelsize": 6})
t1 = pd.read_csv(H / "t1/per_gene.csv"); t2 = pd.read_csv(H / "t2/metrics_per_marker.csv")
cp = pd.read_csv(H / "t3_controls/celltype_per_type.csv"); ex = pd.read_csv(H / "t3_controls/expr_per_gene.csv")
c5 = pd.read_csv(H / "t3/celltype_summary.csv")
ce = pd.read_csv(H / "ceiling/per_gene_ceiling.csv"); ce["fold"] = ce.slide.map({"A3": "A2->A3", "A2": "A3->A2"})
t1 = t1.merge(ce[["fold", "gene", "ceiling"]], on=["fold", "gene"]); ex = ex.merge(ce[["fold", "gene", "ceiling"]], on=["fold", "gene"])
HL = pd.read_csv(H.parent / "J_referee2/outputs/bench_headlines.csv")
PF = pd.read_csv(H.parent / "J_referee2/outputs/bench_perfold_per_target.csv")  # per-target r incl. the 10 um smoothing baseline
DETCOL = {">=10%": ORANGE, "<10%": BLUE}


def title(ax, s):
    ax.set_title(s, loc="left", fontsize=7, fontweight="bold")


def box(ax, i, v, c=BLUE):
    bp = ax.boxplot(v, positions=[i], widths=0.45, patch_artist=True, showfliers=False, medianprops=dict(color=INK, lw=1.0),
                    whiskerprops=dict(color=MUTED, lw=0.6), capprops=dict(color=MUTED, lw=0.6), boxprops=dict(lw=0))
    bp["boxes"][0].set_facecolor(c); bp["boxes"][0].set_alpha(0.85)
    ax.text(i, bp["whiskers"][1].get_ydata()[1] + 0.02, f"{np.median(v):.2f}", ha="center", va="bottom", fontsize=5.5)


fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.9)); ax = axs.ravel()
# A
sets = [("1K→WTx\nkNN-30", t1[t1.model == "knn30"]), ("1K→WTx\nridge", t1[t1.model == "ridge_pc50"]),
        ("H&E\nsurround.", ex[ex.model == "surround"]), ("H&E\ncell crop", ex[ex.model == "own"])]
for i, (_, d) in enumerate(sets):
    g_ = d.assign(q=d.pearson / d.ceiling).replace([np.inf, -np.inf], np.nan).pivot_table(index="gene", columns="fold", values="q").dropna().mean(axis=1)
    box(ax[0], i, g_.clip(-0.5, 1.5)); print("A", i, len(g_), round(g_.median(), 4))
ax[0].set_xticks(range(len(sets)), [s for s, _ in sets], fontsize=5.5); ax[0].axhline(1, c=MUTED, lw=0.7, ls="--"); ax[0].axhline(0, c=GRID, lw=0.6)
ax[0].set_ylim(-0.2, 1.15); ax[0].set_ylabel("per-cell r / noise ceiling"); title(ax[0], "A  Share of the noise ceiling")
# B
p = cp[cp.model.isin(["own", "surround"])].groupby(["cell_type", "model"]).f1.mean().unstack().sort_values("own")
y = np.arange(len(p))
ax[1].hlines(y, p.surround, p.own, color=GRID, lw=1.4, zorder=1)
ax[1].scatter(p.surround, y, s=12, c=MUTED, zorder=3, label="surroundings only"); ax[1].scatter(p.own, y, s=12, c=BLUE, zorder=3, label="cell crop")
ax[1].set_yticks(y, [c.replace(" epithelium", " epi.").replace(" epithelial", " epi.") for c in p.index], fontsize=5.5)
ax[1].set_xlim(0, 0.8); ax[1].set_xlabel("F1 (UNI2-h, 56 µm, balanced)"); ax[1].legend(frameon=False, fontsize=5.5, loc="lower right")
title(ax[1], "B  H&E → cell type, per type")
# C
order = [("majority_class", "Major-\nity"), ("random_control", "Random"), ("conch_112um", "CONCH\n112 µm"), ("uni2_112um", "UNI2-h\n112 µm"), ("uni2_56um", "UNI2-h\n56 µm")]
for i, (m, _) in enumerate(order):
    v = c5[c5.model == m].macro_f1
    ax[2].scatter([i] * len(v), v, s=12, c=MUTED if i < 2 else BLUE, zorder=3, edgecolors="white", lw=0.3)
    ax[2].plot([i - 0.25, i + 0.25], [v.mean()] * 2, c=INK, lw=1.0); ax[2].text(i, v.max() + 0.012, f"{v.mean():.2f}", ha="center", fontsize=5.5)
ax[2].set_xticks(range(len(order)), [l for _, l in order], fontsize=5.5); ax[2].set_ylim(0, 0.34)
ax[2].set_ylabel("macro-F1 (unweighted classifier)"); title(ax[2], "C  H&E encoders and crop size")
# D
mm = t2.groupby(["baseline", "marker", "detection_class"], as_index=False).pearson.mean()
bl = [("matched_gene", "Own\ngene", "matched_gene"), ("celltype_mean", "Cell-type\nmean*", "celltype_mean"), ("ridge_pca50", "Ridge\n50 PCs", "ridge_pca50"),
      ("ridge_hvg2000", "Ridge\n2,000\ngenes", "ridge_hvg2000"), ("smooth", "Ridge,\n10 µm\nsmooth", "ridge_hvg2000_smooth10um")]
rng = np.random.default_rng(0)
for i, (b, _, hm) in enumerate(bl):
    if b == "smooth":  # per-gene (marker gene) r of the 10 um smoothing run, classes taken from the unsmoothed ridge rows
        g_ = mm[mm.baseline == "ridge_hvg2000"][["marker", "detection_class"]].merge(
            PF[(PF.task == "T2") & (PF.model == "ridge_hvg2000_smooth10um")].groupby("gene", as_index=False).r.mean().rename(columns={"gene": "marker", "r": "pearson"}), on="marker")
        d = g_.assign(baseline=b)
    else:
        d = mm[mm.baseline == b]
    for cls, g in d.groupby("detection_class"):
        ax[3].scatter(i + rng.uniform(-0.17, 0.17, len(g)), g.pearson, s=7, c=DETCOL[cls], lw=0.3, edgecolors="white", zorder=3)
    med = d.pearson.median(); ax[3].plot([i - 0.28, i + 0.28], [med] * 2, c=INK, lw=1.2, zorder=4)
    h = HL[(HL.task == "T2") & (HL.metric == "per-cell r, all markers") & (HL.model == hm)].iloc[0]
    ax[3].plot([i + 0.32] * 2, [h.lo, h.hi], c=INK, lw=0.8, zorder=4)
    ax[3].text(i, 0.86, f"{med:.2f}", ha="center", fontsize=5.5)
    print("D", b, len(d), round(med, 4), round(h.value, 4), round(h.lo, 3), round(h.hi, 3))
ax[3].set_xticks(range(len(bl)), [l for _, l, _ in bl], fontsize=5); ax[3].axhline(0, c=GRID, lw=0.6); ax[3].set_ylim(-0.1, 0.98)
ax[3].set_ylabel("per-cell r, 62 markers"); ax[3].set_xlim(-0.5, 4.75)
ax[3].legend(handles=[Line2D([], [], marker="o", ls="", mfc=BLUE, mec="white", ms=4, label="gene in <10% of cells"),
                      Line2D([], [], marker="o", ls="", mfc=ORANGE, mec="white", ms=4, label="gene in ≥10% of cells")],
             frameon=False, fontsize=5.5, loc="lower right", handletextpad=0.1, borderaxespad=0.1)
title(ax[3], "D  RNA → protein, baselines")
# E
f = t2[t2.baseline == "ridge_hvg2000"].pivot_table(index=["marker", "detection_class"], columns="fold", values="pearson").reset_index()
for cls, g in f.groupby("detection_class"):
    ax[4].scatter(g["A2->A3"], g["A3->A2"], s=9, c=DETCOL[cls], lw=0.3, edgecolors="white", zorder=3)
ax[4].plot([0, 0.85], [0, 0.85], c=GRID, lw=0.6, zorder=1); ax[4].set_xlim(0, 0.85); ax[4].set_ylim(0, 0.85)
ax[4].text(0.03, 0.8, f"r = {np.corrcoef(f['A2->A3'], f['A3->A2'])[0, 1]:.2f} across markers", fontsize=5.5)
ax[4].set_xlabel("train A2 → test A3, r"); ax[4].set_ylabel("train A3 → test A2, r"); title(ax[4], "E  RNA → protein, both directions")
# F
d = ex[ex.model == "own"].dropna(subset=["pearson"]); d = d[d.groupby("gene").pearson.transform("size") == 2].groupby("gene")[["pearson", "ceiling"]].mean()  # genes in both folds
print("F", len(d))
ax[5].scatter(d.ceiling, d.pearson, s=7, c=BLUE, lw=0.3, edgecolors="white", zorder=3)
ax[5].plot([0, 1], [0, 1], c=GRID, lw=0.6, zorder=1); ax[5].set_xlim(0, 1); ax[5].set_ylim(-0.05, 1)
for k, g in enumerate(d.nlargest(3, "pearson").index):
    ax[5].annotate(g, (d.ceiling[g], d.pearson[g]), xytext=(-40, 14 - 11 * k), textcoords="offset points", fontsize=5.5, va="center",
                   arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
ax[5].set_xlabel("noise ceiling"); ax[5].set_ylabel("per-cell r from H&E (cell crop)"); title(ax[5], "F  H&E → expression, 177 genes")
fig.tight_layout(w_pad=1.4, h_pad=1.6)
for e in ("png", "pdf"):
    fig.savefig(H / f"figures/benchmark_supp_draft.{e}", dpi=300)
print("ok")

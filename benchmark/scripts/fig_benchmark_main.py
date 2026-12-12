"""Depth-tier benchmark, combined main figure (2026-11-22): held-out-core maps + slide-level summaries per task.

Rows: (1) 1K -> WTx, (2) RNA -> protein, (3) H&E -> cell type, (4) H&E -> expression. Left = maps of one held-out
core in the same-section H&E frame (inputs from fig_spatial_examples.py --extract, spatial_examples/); right = summary
over all cells of the held-out slide, both folds (t1/, t2/, t3/, t3_controls/, ceiling/).
Maps: each scaled to its own 1st-99th percentile; r = Pearson over this core's cells. Blue = per cell, orange = aggregated.
Usage: python fig_benchmark_main.py [--core A2:A2_20]   Output: figures/benchmark_main_draft.{png,pdf}
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from PIL import Image

H = Path(SAHA_DATA_DIR, "analysis/I_depth_benchmark"); X = H / "spatial_examples"
ap = argparse.ArgumentParser(); ap.add_argument("--core", default="A2:A2_20"); a = ap.parse_args()
SL, CORE = a.core.split(":"); tag = f"{SL}_{CORE}"
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1f1f1e", "#6b6a63", "#e4e3dd"
plt.rcParams.update({"font.family": "Arial", "font.size": 6.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.labelsize": 6, "ytick.labelsize": 6})
SEQ = LinearSegmentedColormap.from_list("seq", ["#f2f1ec", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
GROUPS = {"Luminal epithelial": "Luminal", "Seminal vesicle/ED epithelium": "SV/ED epithelium", "Basal epithelial": "Basal / club",
          "Club/hillock epithelial": "Basal / club", "Smooth muscle": "Smooth muscle", "Fibroblast": "Fibroblast",
          "Endothelial": "Endothelial", "Myeloid": "Immune", "Plasma cell": "Immune", "Mast cell": "Immune"}
GCOL = {"Luminal": "#2a78d6", "SV/ED epithelium": "#eb6834", "Basal / club": "#1baf7a", "Smooth muscle": "#eda100",
        "Fibroblast": "#e87ba4", "Endothelial": "#008300", "Immune": "#6250d6"}
UNRES = "#d6d5ce"
# Referee-2 headline table (core-bootstrap 95% CIs, per-fold medians); aggregation = targets present in both folds
HL = pd.read_csv(H.parent / "J_referee2/outputs/bench_headlines.csv")


def hl(task, metric, model):
    d = HL[(HL.task == task) & (HL.metric == metric) & (HL.model == model)]
    return d.iloc[0] if len(d) else None

# ---------------- data ----------------
he = Image.open(X / f"he_{tag}.png"); hj = json.load(open(X / f"he_{tag}.json"))
ct = pd.read_parquet(X / f"core_{tag}_t3ct.parquet")
xy = ct.set_index("rna_cell")[["svs_x_ref", "svs_y_ref"]]
xy = pd.DataFrame({"px": (xy.svs_x_ref - hj["x0"]) / hj["ds"], "py": (xy.svs_y_ref - hj["y0"]) / hj["ds"]})
m1 = pd.read_parquet(X / f"core_{tag}_t1.parquet"); m2 = pd.read_parquet(X / f"core_{tag}_t2.parquet")
m3 = pd.read_parquet(X / f"core_{tag}_t3ex.parquet")
t1 = pd.read_csv(H / "t1/per_gene.csv"); t2 = pd.read_csv(H / "t2/metrics_per_marker.csv")
cs = pd.read_csv(H / "t3_controls/celltype_summary.csv"); ex = pd.read_csv(H / "t3_controls/expr_per_gene.csv")
maj = pd.read_csv(H / "t3/celltype_summary.csv").query("model == 'majority_class'")
ce = pd.read_csv(H / "ceiling/per_gene_ceiling.csv"); ce["fold"] = ce.slide.map({"A3": "A2->A3", "A2": "A3->A2"})
t1 = t1.merge(ce[["fold", "gene", "ceiling"]], on=["fold", "gene"], how="left")
ex = ex.merge(ce[["fold", "gene", "ceiling"]], on=["fold", "gene"], how="left")

# ---------------- layout ----------------
W = 7.2
fig = plt.figure(figsize=(W, 8.4))
outer = fig.add_gridspec(4, 1, hspace=0.42, left=0.07, right=0.99, top=0.955, bottom=0.04)
RATIOS = [1, 1, 1, 1, 0.42, 1.6]          # 5th column = gap before the summary panel
rows = [outer[i].subgridspec(1, 6, width_ratios=RATIOS, wspace=0.12) for i in range(4)]
map_w_in = W * 0.92 / sum(RATIOS)                       # approx. width of one map panel
PT_PER_PX = map_w_in * 72 / he.size[0]
S = (15 / hj["um_per_px"] * PT_PER_PX) ** 2             # marker area ~ a 15 um disc (cell spacing ~12 um)


def frame(ax, title=None):
    ax.set_xlim(0, he.size[0]); ax.set_ylim(he.size[1], 0); ax.set_aspect("equal"); ax.axis("off")
    if title:
        ax.set_title(title, fontsize=6, pad=2, color=INK)


def scalebar(ax, um=200):
    L = um / hj["um_per_px"]; x1 = he.size[0] * 0.97; y = he.size[1] * 1.03
    ax.plot([x1 - L, x1], [y, y], c=INK, lw=1.2, solid_capstyle="butt", clip_on=False)
    ax.text(x1 - L / 2, y + he.size[1] * 0.06, f"{um} µm", ha="center", va="top", fontsize=5.5)


def r(p, t):
    m = np.isfinite(p) & np.isfinite(t); return np.corrcoef(p[m], t[m])[0, 1]


def smap(ax, d, col, title):
    d = d.join(xy, on="rna_cell", how="inner"); v = d[col].values
    lo, hi = np.nanpercentile(v, [1, 99]); o = np.argsort(v)
    ax.scatter(d.px.values[o], d.py.values[o], c=v[o], cmap=SEQ, vmin=lo, vmax=hi, s=S, lw=0, rasterized=True)
    frame(ax, title)


def letter(ax, s, dx=-0.08):
    ax.text(dx, 1.13, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def rowlabel(ax, s):
    ax.text(-0.2, 0.5, s, transform=ax.transAxes, rotation=90, ha="center", va="center", fontsize=7, fontweight="bold", color=INK)


def boxes(ax, df, models, labels, cols, task, metrics):
    """one box per model/metric over the targets present in both folds (fold mean per target); bar = 95% CI of the
    median (core bootstrap), open dots = per-fold medians (from bench_headlines.csv; absent for models without a headline row)."""
    for i, m in enumerate(models):
        d = df[df.model == m]
        for off, (col, c), met in zip((-0.17, 0.17), cols, metrics):
            v = d.pivot_table(index="gene", columns="fold", values=col).dropna().mean(axis=1)
            bp = ax.boxplot(v, positions=[i + off], widths=0.28, patch_artist=True, showfliers=False,
                            medianprops=dict(color=INK, lw=1.0), whiskerprops=dict(color=MUTED, lw=0.6),
                            capprops=dict(color=MUTED, lw=0.6), boxprops=dict(lw=0))
            bp["boxes"][0].set_facecolor(c); bp["boxes"][0].set_alpha(0.85)
            top = bp["whiskers"][1].get_ydata()[1]; h = hl(task, met, m) if met else None
            if h is not None:
                ax.plot([i + off] * 2, [h.lo, h.hi], c=INK, lw=0.8, zorder=5)
                ax.scatter([i + off - 0.07, i + off + 0.07], [h["A2->A3_median"], h["A3->A2_median"]], s=5, fc="white", ec=INK, lw=0.5, zorder=6)
                top = max(top, h.hi, h["A2->A3_median"], h["A3->A2_median"])
            ax.text(i + off, top + 0.02, f"{round(v.median(), 2) + 0:.2f}", ha="center", va="bottom", fontsize=5.5)
            print("box", task, m, col, f"n={len(v)} median={v.median():.4f}")
    ax.set_xticks(range(len(models)), labels); ax.axhline(0, c=GRID, lw=0.6, zorder=0)


def both(d):
    """genes with a finite value in both folds"""
    return d.pivot_table(index="gene", columns="fold", values="pearson").dropna().index


def ceiling(ax, v, below=False):
    ax.axhline(v, c=MUTED, lw=0.7, ls="--", zorder=0)
    ax.text(0.99 if below else 0.01, v - 0.02 if below else v + 0.02, f"ceiling {v:.2f}", transform=ax.get_yaxis_transform(), ha="right" if below else "left",
            va="top" if below else "bottom", fontsize=5.5, color=MUTED)


def summary(gs):
    ax = fig.add_subplot(gs); ax.set_box_aspect(0.78); return ax


leg_pc = [Line2D([], [], marker="s", ls="", c=BLUE, ms=4, label="per cell"), Line2D([], [], marker="s", ls="", c=ORANGE, ms=4, label="aggregated")]

# ---- row 1: 1K -> WTx ----
A = [fig.add_subplot(rows[0][0, j]) for j in range(4)]
for k, g in enumerate(["ACP3", "CNN1"]):
    d = m1[m1.gene == g]
    smap(A[2 * k], d, "measured", f"{g}, measured")
    smap(A[2 * k + 1], d, "predicted", f"{g}, from 1K (r = {r(d.predicted.values, d.measured.values):.2f})")
letter(A[0], "A"); rowlabel(A[0], "1K → WTx"); scalebar(A[3])
ax = summary(rows[0][0, 5]); letter(ax, "B", -0.3)
boxes(ax, t1, ["knn30", "ridge_pc50"], ["kNN-30", "Ridge"], [("pearson", BLUE), ("core_pseudobulk_pearson", ORANGE)], "T1",
      ["per-cell r (median over genes)", "core pseudobulk r"])
ceiling(ax, t1.groupby("gene").ceiling.mean()[both(t1[t1.model == "ridge_pc50"])].median())
ax.set_ylim(-0.1, 1.12); ax.set_ylabel("r, 1,728 non-panel genes", fontsize=6)
ax.legend(handles=[leg_pc[0], Line2D([], [], marker="s", ls="", c=ORANGE, ms=4, label="core mean")], frameon=False, fontsize=5.5,
          loc="center", bbox_to_anchor=(0.66, 0.43), handletextpad=0.1)

# ---- row 2: RNA -> protein ----
C = [fig.add_subplot(rows[1][0, j]) for j in range(3)]
d = m2[m2.marker == "CD38"]
smap(C[0], d, "measured", "CD38 protein, measured")
smap(C[1], d, "predicted", f"from transcriptome (r = {r(d.predicted.values, d.measured.values):.2f})")
smap(C[2], d, "own_gene", f"from CD38 RNA (r = {r(d.own_gene.values, d.measured.values):.2f})")
letter(C[0], "C"); rowlabel(C[0], "RNA → protein"); scalebar(C[2])
ax = summary(rows[1][0, 5]); letter(ax, "D", -0.3)
col = {">=10%": ORANGE, "<10%": BLUE}
w = t2.groupby(["baseline", "marker", "detection_class"], as_index=False).pearson.mean() \
      .pivot_table(index=["marker", "detection_class"], columns="baseline", values="pearson").reset_index()
for cls, g in w.groupby("detection_class"):
    ax.scatter(g.matched_gene, g.ridge_hvg2000, s=8, c=col[cls], lw=0.3, edgecolors="white", zorder=3)
cd = w[w.marker == "CD38"].iloc[0]
ax.annotate("CD38", (cd.matched_gene, cd.ridge_hvg2000), xytext=(14, -2), textcoords="offset points", fontsize=5.5,
            va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
ax.plot([-0.1, 0.85], [-0.1, 0.85], c=GRID, lw=0.6, zorder=1); ax.set_xlim(-0.1, 0.85); ax.set_ylim(-0.1, 0.85)
ax.set_xlabel("from own gene, r", fontsize=6); ax.set_ylabel("from transcriptome, r", fontsize=6)
a_, b_ = hl("T2", "per-cell r, all markers", "matched_gene"), hl("T2", "per-cell r, all markers", "ridge_hvg2000")
c_ = hl("T2", "per-cell r, markers with gene detected in >=10% of cells", "ridge_hvg2000")
ax.text(0.97, 0.04, f"62 markers; median {a_.value:.2f} → {b_.value:.2f}\n[95% CI {b_.lo:.2f}–{b_.hi:.2f}]; ≥10% (n = 6): {c_.value:.2f}", transform=ax.transAxes,
        ha="right", va="bottom", fontsize=5.5, color=INK)
print("D", a_.value, b_.value, b_.lo, b_.hi, c_.value, c_.lo, c_.hi, "median of fold-mean markers", w.matched_gene.median(), w.ridge_hvg2000.median())
ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc=BLUE, mec="white", ms=4, label="gene in <10% of cells"),
                   Line2D([], [], marker="o", ls="", mfc=ORANGE, mec="white", ms=4, label="gene in ≥10% of cells")],
          frameon=False, fontsize=5.5, loc="lower right", bbox_to_anchor=(1.0, 0.16), handletextpad=0.1, borderaxespad=0.1)
# shared colour scale in the free map slot
cb = fig.add_subplot(rows[1][0, 3]); cb.axis("off")
cax = cb.inset_axes([0.15, 0.42, 0.7, 0.07])
cax.imshow(np.linspace(0, 1, 256)[None, :], cmap=SEQ, aspect="auto"); cax.set_xticks([0, 255], ["low", "high"], fontsize=5.5)
cax.set_yticks([]); [sp_.set_visible(False) for sp_ in cax.spines.values()]; cax.tick_params(length=0)
cb.text(0.5, 0.6, "Maps: each scaled to its own\n1st–99th percentile", transform=cb.transAxes, ha="center", va="bottom", fontsize=5.5, color=MUTED)

# ---- row 3: H&E -> cell type ----
E = [fig.add_subplot(rows[2][0, j]) for j in range(4)]
E[0].imshow(he); frame(E[0], "Same-section H&E"); scalebar(E[0])
dd = ct.join(xy, on="rna_cell"); lab = (ct.ref_type != "Unresolved").values
acc = (ct.pred_type[lab] == ct.ref_type[lab]).mean()
for k, (cname, ttl) in enumerate([("ref_type", "Cell type from RNA"), ("pred_type", f"Cell type from H&E ({acc:.0%} agree)")]):
    c = dd[cname].map(GROUPS).map(GCOL).fillna(UNRES).values
    c = np.where(lab, c, UNRES)              # compare only where an RNA label exists
    E[k + 1].scatter(dd.px, dd.py, c=c, s=S, lw=0, rasterized=True); frame(E[k + 1], ttl)
E[3].axis("off")
E[3].legend(handles=[Line2D([], [], marker="o", ls="", mfc=v, mec="none", ms=4, label=k) for k, v in GCOL.items()]
            + [Line2D([], [], marker="o", ls="", mfc=UNRES, mec="none", ms=4, label="Unresolved")],
            frameon=False, fontsize=5.8, loc="center left", handletextpad=0.1, labelspacing=0.45, borderaxespad=0)
letter(E[0], "E"); rowlabel(E[0], "H&E → cell type")
ax = summary(rows[2][0, 5]); letter(ax, "F", -0.3)
order = [("majority", "Major-\nity"), ("random", "Ran-\ndom"), ("surround", "Surr.\nonly"), ("own", "Cell\ncrop"), ("own+surround", "Cell +\nsurr."),
         ("position+area", "Pos. +\narea"), ("core_oracle", "Core\noracle")]
FM = "macro-F1 (10 types)"
for i, (m, _) in enumerate(order):
    if m in ("position+area", "core_oracle"):
        h = hl("T3", FM, m); v = pd.Series([h["A2->A3_median"], h["A3->A2_median"]]); mean = h.value
    else:
        v = maj.macro_f1 if m == "majority" else cs[cs.model == m].macro_f1; mean = v.mean(); h = hl("T3", FM, m)
    ax.scatter([i] * len(v), v, s=10, c=MUTED if m in ("majority", "random", "position+area", "core_oracle") else BLUE, zorder=3, edgecolors="white", lw=0.3)
    ax.plot([i - 0.25, i + 0.25], [mean] * 2, c=INK, lw=1.0)
    top = max(v.max(), h.hi if h is not None else 0)
    if h is not None:
        ax.plot([i, i], [h.lo, h.hi], c=INK, lw=0.7, zorder=2)
    ax.text(i, top + 0.015, f"{mean:.2f}", ha="center", fontsize=5.5)
    print("F", m, round(mean, 4), None if h is None else (round(h.lo, 3), round(h.hi, 3)))
ax.set_xticks(range(len(order)), [l for _, l in order], fontsize=5); ax.set_ylim(0, 0.36)
ax.set_ylabel("macro-F1, 10 cell types", fontsize=6)

# ---- row 4: H&E -> expression ----
G = [fig.add_subplot(rows[3][0, j]) for j in range(4)]
for k, g in enumerate(["KLK3", "MYH11"]):
    d = m3[m3.gene == g]
    smap(G[2 * k], d, "measured", f"{g}, measured")
    smap(G[2 * k + 1], d, "predicted", f"{g}, from H&E (r = {r(d.predicted.values, d.measured.values):.2f})")
letter(G[0], "G"); rowlabel(G[0], "H&E → expression"); scalebar(G[3])
ax = summary(rows[3][0, 5]); letter(ax, "H", -0.3)
boxes(ax, ex, ["random", "surround", "own"], ["Random\nembed.", "Surround-\nings only", "Cell\ncrop"],
      [("pearson", BLUE), ("pseudobulk_pearson", ORANGE)], "T3", ["expression per-cell r (200 HVG)", None])
ceiling(ax, ex.groupby("gene").ceiling.mean()[both(ex[ex.model == "own"])].median(), below=True)
ax.set_ylim(-0.3, 1.15); ax.set_ylabel("r, 177 genes", fontsize=6)
ax.legend(handles=[leg_pc[0], Line2D([], [], marker="s", ls="", c=ORANGE, ms=4, label="cell-type mean")], frameon=False, fontsize=5.5,
          loc="upper left", handletextpad=0.1, borderaxespad=0.1)

for e in ("png", "pdf"):
    fig.savefig(H / f"figures/benchmark_main_draft.{e}", dpi=300)
print("ok", tag, "| marker area", round(S, 2))

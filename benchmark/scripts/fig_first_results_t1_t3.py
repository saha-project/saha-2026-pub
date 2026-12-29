"""First-results figure for benchmark tasks 1 (1K panel -> transcriptome) and 3 (same-section H&E -> molecular).
Blue = per-cell accuracy, orange = aggregated (core or cell-type means). Dots = folds where only two values exist.
Output: figures/first_results_T1_T3.{png,pdf}
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt

H = Path(SAHA_DATA_DIR, "analysis/I_depth_benchmark")
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1f1f1e", "#6b6a63", "#e4e3dd"
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
t1 = pd.read_csv(H / "t1/per_gene.csv")
ct = pd.read_csv(H / "t3/celltype_summary.csv"); pt = pd.read_csv(H / "t3/celltype_per_type.csv")
ex = pd.read_csv(H / "t3/expr_per_gene.csv")


def paired_boxes(ax, df, models, labels, a_col, b_col, a_lab, b_lab):
    for i, mname in enumerate(models):
        d = df[df.model == mname]
        for off, colname, c in ((-0.17, a_col, BLUE), (0.17, b_col, ORANGE)):
            v = d.groupby("gene")[colname].mean().dropna()
            bp = ax.boxplot(v, positions=[i + off], widths=0.28, patch_artist=True, showfliers=False,
                            medianprops=dict(color=INK, lw=1.2), whiskerprops=dict(color=MUTED, lw=0.8),
                            capprops=dict(color=MUTED, lw=0.8), boxprops=dict(lw=0))
            bp["boxes"][0].set_facecolor(c); bp["boxes"][0].set_alpha(0.85)
            ax.text(i + off, v.median() + 0.03, f"{v.median():.2f}", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(range(len(models)), labels, fontsize=7)
    ax.axhline(0, c=GRID, lw=0.8, zorder=0)
    ax.plot([], [], "s", c=BLUE, label=a_lab); ax.plot([], [], "s", c=ORANGE, label=b_lab)
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(0.0, 0.55), handletextpad=0.2)


fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6)); ax = axs.ravel()
# A  T1
paired_boxes(ax[0], t1, ["knn30", "ridge_pc50", "ridge_1k"], ["kNN-30", "Ridge\n50 PCs", "Ridge\n1K genes"],
             "pearson", "core_pseudobulk_pearson", "per cell", "per core (mean)")
ax[0].set_ylim(-0.2, 1.15); ax[0].set_ylabel("Pearson r, 2,000 non-panel genes")
ax[0].set_title("A  1K panel → transcriptome", loc="left", fontsize=8, fontweight="bold")
# B  T3 cell type macro-F1
order = ["majority_class", "random_control", "conch_112um", "uni2_112um", "uni2_56um"]
lab = ["Majority\nclass", "Random\nembedding", "CONCH\n112 µm", "UNI2-h\n112 µm", "UNI2-h\n56 µm"]
for i, mname in enumerate(order):
    v = ct[ct.model == mname].macro_f1
    ax[1].scatter([i] * len(v), v, s=16, c=BLUE if "uni2" in mname or "conch" in mname else MUTED, zorder=3,
                  edgecolors="white", linewidths=0.4)
    ax[1].plot([i - 0.25, i + 0.25], [v.mean()] * 2, c=INK, lw=1.2)
ax[1].set_xticks(range(len(order)), lab, fontsize=7); ax[1].set_ylim(0, 0.4)
ax[1].set_ylabel("Macro-F1, 10 cell types")
ax[1].set_title("B  H&E → cell type", loc="left", fontsize=8, fontweight="bold")
# C  per-type F1 (UNI2-h 56 um)
p = pt[pt.model == "uni2_56um"].groupby("cell_type").f1.mean().sort_values()
ax[2].barh(range(len(p)), p.values, color=BLUE, height=0.65)
ax[2].set_yticks(range(len(p)), [c.replace(" epithelium", " epi.").replace(" epithelial", " epi.") for c in p.index], fontsize=6.5)
for y, v in enumerate(p.values):
    ax[2].text(v + 0.01, y, f"{v:.2f}", va="center", fontsize=6.5, color=INK)
ax[2].set_xlim(0, 0.85); ax[2].set_xlabel("F1 (UNI2-h, 56 µm)")
ax[2].set_title("C  Per cell type", loc="left", fontsize=8, fontweight="bold")
# D  T3 expression
paired_boxes(ax[3], ex, ["random_control", "conch_112um", "uni2_112um", "uni2_56um"], ["Random", "CONCH\n112", "UNI2-h\n112", "UNI2-h\n56"],
             "pearson", "pseudobulk_pearson", "per cell", "cell-type mean")
ax[3].set_ylim(-0.3, 1.2); ax[3].set_ylabel("Pearson r, 200 genes")
ax[3].set_title("D  H&E → expression", loc="left", fontsize=8, fontweight="bold")
fig.tight_layout(w_pad=1.5, h_pad=1.8)
for e in ("png", "pdf"):
    fig.savefig(H / f"figures/first_results_T1_T3.{e}", dpi=300)
print("ok")

"""First-results figure for benchmark task 2 (RNA -> protein, same section). Local, from t2/metrics_per_marker.csv.
Panels: A per-marker per-cell Pearson by baseline (dots = markers, mean of the two slide folds);
B own-gene vs transcriptome model per marker; C fold reproducibility (A2->A3 vs A3->A2) for the transcriptome model.
Output: figures/first_results_T2_rna_to_protein.{png,pdf}
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt

H = Path(SAHA_DATA_DIR, "analysis/I_depth_benchmark")
m = pd.read_csv(H / "t2/metrics_per_marker.csv")
(H / "figures").mkdir(exist_ok=True)
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1f1f1e", "#6b6a63", "#e4e3dd"
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
order = ["matched_gene", "celltype_mean", "ridge_pca50", "ridge_hvg2000"]
names = {"matched_gene": "Own\ngene", "celltype_mean": "Cell-type\nmean*",
         "ridge_pca50": "Ridge\n50 PCs", "ridge_hvg2000": "Ridge\n2,000 genes"}
mm = m.groupby(["baseline", "marker", "detection_class"], as_index=False).pearson.mean()
col = {">=10%": ORANGE, "<10%": BLUE}

fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [1.4, 1, 1]})
# A
rng = np.random.default_rng(0)
for i, b in enumerate(order):
    d = mm[mm.baseline == b]
    for cls, g in d.groupby("detection_class"):
        ax[0].scatter(i + rng.uniform(-0.18, 0.18, len(g)), g.pearson, s=10, c=col[cls], linewidths=0.4,
                      edgecolors="white", zorder=3, label=None)
    med = d.pearson.median()
    ax[0].plot([i - 0.3, i + 0.3], [med, med], c=INK, lw=1.5, zorder=4)
    ax[0].text(i + 0.32, med, f"{med:.2f}", va="center", fontsize=7, color=INK)
ax[0].set_xticks(range(len(order)), [names[b] for b in order], fontsize=7)
ax[0].set_ylabel("Per-cell Pearson r (held-out slide)")
ax[0].axhline(0, c=GRID, lw=0.8, zorder=1); ax[0].set_ylim(-0.1, 0.85)
ax[0].text(0, -0.36, "* uses the curated labels on the test slide (a reference, not a model)", fontsize=6, color=MUTED, transform=ax[0].get_yaxis_transform())
ax[0].set_title("A  Protein from RNA, 62 markers", loc="left", fontsize=8, fontweight="bold")
# B
w = mm.pivot_table(index=["marker", "detection_class"], columns="baseline", values="pearson").reset_index()
for cls, g in w.groupby("detection_class"):
    ax[1].scatter(g.matched_gene, g.ridge_hvg2000, s=12, c=col[cls], linewidths=0.4, edgecolors="white", zorder=3)
ax[1].plot([-0.1, 0.85], [-0.1, 0.85], c=GRID, lw=0.8, zorder=1)
for k, (_, r) in enumerate(w.nlargest(4, "ridge_hvg2000").iterrows()):
    ax[1].annotate(r.marker, (r.matched_gene, r.ridge_hvg2000), xytext=(22, 10 - 9 * k), textcoords="offset points", fontsize=6.5, color=INK,
                   va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
from matplotlib.lines import Line2D
ax[1].legend(handles=[Line2D([], [], marker="o", ls="", mfc=BLUE, mec="white", ms=5, label="gene in <10% of cells"),
                      Line2D([], [], marker="o", ls="", mfc=ORANGE, mec="white", ms=5, label="gene in ≥10% of cells")],
             frameon=False, fontsize=6.5, loc="lower right", handletextpad=0.1)
ax[1].set_xlim(-0.1, 0.85); ax[1].set_ylim(-0.1, 0.85)
ax[1].set_xlabel("Own gene, per-cell r"); ax[1].set_ylabel("Ridge (2,000 genes), per-cell r")
ax[1].set_title("B  Transcriptome vs own gene", loc="left", fontsize=8, fontweight="bold")
# C
f = m[m.baseline == "ridge_hvg2000"].pivot_table(index=["marker", "detection_class"], columns="fold", values="pearson").reset_index()
for cls, g in f.groupby("detection_class"):
    ax[2].scatter(g["A2->A3"], g["A3->A2"], s=12, c=col[cls], linewidths=0.4, edgecolors="white", zorder=3)
ax[2].plot([0, 0.85], [0, 0.85], c=GRID, lw=0.8, zorder=1)
rr = np.corrcoef(f["A2->A3"], f["A3->A2"])[0, 1]
ax[2].text(0.03, 0.8, f"r = {rr:.2f} across markers", fontsize=7, color=INK)
ax[2].set_xlim(0, 0.85); ax[2].set_ylim(0, 0.85)
ax[2].set_xlabel("Train A2 → test A3, r"); ax[2].set_ylabel("Train A3 → test A2, r")
ax[2].set_title("C  Both directions agree", loc="left", fontsize=8, fontweight="bold")
fig.tight_layout(w_pad=1.2, rect=(0, 0.04, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(H / f"figures/first_results_T2_rna_to_protein.{ext}", dpi=300)
print("fold r", round(rr, 3))

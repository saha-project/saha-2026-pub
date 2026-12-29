"""Spatial plausibility maps: one dense 1.2 mm window per acquisition, release lineage vs new lineage vs marker label.
Writes outputs/maps/<sid>.png. Reads outputs/cells_<sid>.parquet."""
import glob, os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from annot_lib import P

COL = {"Epithelial": "#1f77b4", "Hepatocyte": "#17becf", "Endocrine": "#e377c2", "Endothelial": "#d62728", "Stromal": "#8c564b",
       "T/NK": "#2ca02c", "B": "#ff7f0e", "Plasma": "#9467bd", "Myeloid": "#bcbd22", "Mast": "#7f7f7f", "Granulocyte": "#aec7e8",
       "Erythroid": "#ff9896", "Megakaryocyte": "#c5b0d5", "HSPC": "#98df8a", "Glia/Neural": "#c49c94", "Unresolved": "#dddddd", "none": "#dddddd"}
UM = 0.12028
WIN = 1200 / UM
os.makedirs(f"{P}/outputs/maps", exist_ok=True)
for f in sorted(glob.glob(f"{P}/outputs/cells_SAHA_CR_*.parquet")):
    d = pd.read_parquet(f)
    q = d[d.qc_cell]
    # densest window on a coarse grid
    gx, gy = (q.x_px // WIN).astype(int), (q.y_px // WIN).astype(int)
    cx, cy = pd.Series(list(zip(gx, gy))).value_counts().index[0]
    w = q[(gx == cx) & (gy == cy)]
    schemes = [("release_lineage", "release"), ("label_broad_call", "new (R2)"), ("allgenes_broad_call", "new, all genes (R1)"), ("marker_label", "marker score")]
    fig, ax = plt.subplots(1, 4, figsize=(20, 5.6))
    for a, (c, t) in zip(ax, schemes):
        a.scatter(w.x_px * UM, w.y_px * UM, s=1.5, c=w[c].map(COL).fillna("#000000"), linewidths=0)
        vc = w[c].value_counts(normalize=True).head(5)
        a.set_title(f"{t}\n" + ", ".join(f"{k} {v:.0%}" for k, v in vc.items()), fontsize=8)
        a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
    labs = sorted(set(w[[c for c, _ in schemes]].values.ravel()) & set(COL))
    fig.legend([plt.Line2D([], [], marker="o", ls="", color=COL[l]) for l in labs], labs, loc="lower center", ncol=len(labs), fontsize=8)
    fig.suptitle(f"{d.sample_id.iloc[0]}: 1.2 mm window, {len(w):,} QC cells", fontsize=10)
    fig.savefig(f"{P}/outputs/maps/{d.sample_id.iloc[0]}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f, len(w))

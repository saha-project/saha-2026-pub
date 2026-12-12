"""Whole-acquisition maps for human review: release lineage vs new (R2) lineage vs new high-confidence only.
Writes outputs/maps_full/<sid>.png. Reads outputs/cells_<sid>.parquet. Cells failing QC drawn faint grey for tissue outline."""
import glob, os, sys, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COL = {"Epithelial": "#1f77b4", "Hepatocyte": "#17becf", "Endocrine": "#e377c2", "Endothelial": "#d62728", "Stromal": "#8c564b",
       "T/NK": "#2ca02c", "B": "#ff7f0e", "Plasma": "#9467bd", "Myeloid": "#bcbd22", "Mast": "#7f7f7f", "Granulocyte": "#aec7e8",
       "Erythroid": "#ff9896", "Megakaryocyte": "#c5b0d5", "HSPC": "#98df8a", "Glia/Neural": "#c49c94", "Unresolved": "#dddddd", "none": "#dddddd"}
UM = 0.12028  # µm per px, as 06_maps.py
OUT = f"{P}/outputs/maps_full"
os.makedirs(OUT, exist_ok=True)
files = sorted(glob.glob(f"{P}/outputs/cells_SAHA_CR_*.parquet"))
if len(sys.argv) > 1:
    files = [f for f in files if any(k in f for k in sys.argv[1:])]
for f in files:
    d = pd.read_parquet(f, columns=["sample_id", "x_px", "y_px", "qc_cell", "release_lineage", "label_broad_call", "confidence"])
    sid = d.sample_id.iloc[0]
    q, bad = d[d.qc_cell], d[~d.qc_cell]
    s = max(0.05, min(1.5, 4e4 / len(q)))  # ponytail: point size from cell count; tune if a map looks too sparse/dense
    hi = q[q.confidence == "high"]
    panels = [(q, "release_lineage", "release"), (q, "label_broad_call", "new (R2)"), (hi, "label_broad_call", f"new, high confidence only ({len(hi)/len(q):.0%} of QC cells)")]
    xr, yr = d.x_px.max() - d.x_px.min(), d.y_px.max() - d.y_px.min()
    fig, ax = plt.subplots(1, 3, figsize=(21, 7 * yr / xr + 1.2))
    for a, (w, c, t) in zip(ax, panels):
        a.scatter(bad.x_px * UM / 1000, bad.y_px * UM / 1000, s=s, c="#f2f2f2", linewidths=0, rasterized=True)
        a.scatter(w.x_px * UM / 1000, w.y_px * UM / 1000, s=s, c=w[c].map(COL).fillna("#000000"), linewidths=0, rasterized=True)
        vc = w[c].value_counts(normalize=True).head(6)
        a.set_title(f"{t}\n" + ", ".join(f"{k} {v:.0%}" for k, v in vc.items()), fontsize=9)
        a.set_aspect("equal"); a.invert_yaxis(); a.set_xlabel("mm", fontsize=8); a.tick_params(labelsize=7)
    labs = sorted(set(q[["release_lineage", "label_broad_call"]].values.ravel()) & set(COL))
    fig.legend([plt.Line2D([], [], marker="o", ls="", color=COL[l]) for l in labs], labs, loc="lower center", ncol=len(labs), fontsize=9)
    fig.suptitle(f"{sid}: whole acquisition, {len(q):,} QC cells (grey: {len(bad):,} cells failing QC)", fontsize=11)
    fig.savefig(f"{OUT}/{sid}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(sid, len(q))

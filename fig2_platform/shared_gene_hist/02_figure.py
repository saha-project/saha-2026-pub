"""Appendix + ileum CosMx 1K vs Xenium 377: per-cell histograms on the 121 shared genes + background bar
with and without Xenium's Q>=20 filter. Inputs: shared_counts_cells.parquet (01_shared_counts.py on Cayuga),
background_ratio_ape_ile.csv. Output: shared_gene_platform.{png,pdf}"""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
C = {"cosmx": "#a6192e", "xenium": "#0b4ea2"}
d = pd.read_parquet(f"{H}/shared_counts_cells.parquet")
bg = pd.read_csv(f"{H}/background_ratio_ape_ile.csv").dropna(subset=["ratio"])
fig, ax = plt.subplots(1, 5, figsize=(15, 3.1), gridspec_kw={"width_ratios": [1, 1, 1, 1, 0.9]})
panels = [("total_counts", "transcripts per cell (all panel genes)"), ("shared_counts", "transcripts per cell (121 shared genes)"),
          ("shared_genes", "genes per cell (121 shared genes)"), ("area_um2", "cell area (µm²)")]
lab = {"cosmx": "CosMx 1K", "xenium": "Xenium 377"}
for a, (col, xl) in zip(ax, panels):
    # integer-aligned log bins (counts are integers; plain log bins give a comb at low values); area is continuous
    bins = np.logspace(0, 3.4, 60) if col == "area_um2" else np.unique(np.round(np.logspace(0, 3.4, 60))) - 0.5
    for p in ["cosmx", "xenium"]:
        v = d.loc[d.platform == p, col].to_numpy(float); v = v[v > 0]
        w = np.ones_like(v) / len(v) / np.diff(np.log10(bins))[np.clip(np.digitize(v, bins) - 1, 0, len(bins) - 2)]
        a.hist(v, bins=bins, weights=w, histtype="stepfilled", alpha=0.35, color=C[p])
        a.hist(v, bins=bins, weights=w, histtype="step", lw=1.4, color=C[p],
               label=f"{lab[p]} (median {np.median(d.loc[d.platform == p, col]):.0f})")
    a.set_xscale("log"); a.set_yticks([]); a.spines["left"].set_visible(False); a.set_xlabel(xl)
    a.legend(frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.0))
a = ax[4]
grp = [("CosMx 1K", "none", "CosMx 1K", C["cosmx"]), ("Xenium 377", "Q>=20", "Xenium 377\nQ≥20", C["xenium"]),
       ("Xenium 377", "none", "Xenium 377\nunfiltered", "#7fa6d6")]
for i, (pl, f, xl, col) in enumerate(grp):
    v = bg[(bg.platform == pl) & (bg["filter"] == f)].ratio
    a.bar(i, v.median(), color=col, width=0.7)
    a.scatter(i + np.linspace(-0.18, 0.18, len(v)), v, s=8, color="k", zorder=3, lw=0)
m = {(pl, f): bg[(bg.platform == pl) & (bg["filter"] == f)].ratio.median() for pl, f, _, _ in grp}
a.set_yscale("log"); a.set_xticks(range(3), [g[2] for g in grp], fontsize=7)
a.set_ylabel("neg-probe ÷ gene counts, per probe\n(non-specific background)", fontsize=7)
a.set_title(f"CosMx ÷ Xenium: {m['CosMx 1K','none']/m['Xenium 377','Q>=20']:.0f}× (Q≥20), "
            f"{m['CosMx 1K','none']/m['Xenium 377','none']:.0f}× (unfiltered)\nbar = median, dots = runs/regions", fontsize=7)
n = d.groupby("platform").size()
fig.suptitle(f"Same tissue cores (appendix + ileum), {n.sum():,} cells after QC "
             f"(CosMx {n['cosmx']:,}; Xenium {n['xenium']:,}, two replicate runs)", x=0.01, ha="left", fontsize=9, color="#555")
fig.tight_layout()
for e in ("png", "pdf"): fig.savefig(f"{H}/shared_gene_platform.{e}", dpi=300)
print(d.groupby("platform")[["total_counts", "shared_counts", "shared_genes", "area_um2"]].median())

"""Spatial example maps on held-out cores for Figs 2-4 (2026-11-22).

Step 1 (once, --extract <pred_dir>): cut the per-cell predictions from Cayuga out/pred/*.parquet down to the
example cores -> spatial_examples/core_<slide>_<core>_{t1,t2,t3ct,t3ex}.parquet (small, kept with the figures).
Step 2: render, all in the same-section H&E pixel frame (spatial_examples/he_<slide>_<core>.png/.json):
  spatial_T1.*  1K -> WTx: genes not on the panel, measured (WTx) vs predicted from the 1K genes
  spatial_T2.*  RNA -> protein: measured protein vs predicted from the transcriptome vs the protein's own gene
  spatial_T3.*  H&E -> cell type and expression
Every map is scaled to its own 1st-99th percentile (ridge predictions are shrunk toward the mean).
r in each title = Pearson over the cells of this core. Cells off the H&E tissue (no H&E coordinate) are not drawn.
Usage: python fig_spatial_examples.py [--extract PRED_DIR] [--core A3:A3_gc07]
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from PIL import Image

H = Path(SAHA_DATA_DIR, "analysis/I_depth_benchmark"); X = H / "spatial_examples"
ap = argparse.ArgumentParser(); ap.add_argument("--extract"); ap.add_argument("--core", default="A3:A3_gc07"); a = ap.parse_args()
SL, CORE = a.core.split(":"); tag = f"{SL}_{CORE}"
T1G, T2M, T3G = ["ACP3", "CNN1"], ["CD38", "EpCAM"], ["KLK3", "MYH11"]

if a.extract:
    P = Path(a.extract)
    sel = lambda f, **kw: pd.read_parquet(P / f, filters=[("slide", "==", SL), ("core_id", "==", CORE)], **kw)
    sel("t3_celltype.parquet").to_parquet(X / f"core_{tag}_t3ct.parquet", index=False)
    sel("t3_expr.parquet").query("gene in @T3G").to_parquet(X / f"core_{tag}_t3ex.parquet", index=False)
    sel("t1.parquet").query("gene in @T1G").to_parquet(X / f"core_{tag}_t1.parquet", index=False)
    sel("t2.parquet").query("marker in @T2M").to_parquet(X / f"core_{tag}_t2.parquet", index=False)

INK, MUTED = "#1f1f1e", "#6b6a63"
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.titlesize": 7, "text.color": INK})
SEQ = LinearSegmentedColormap.from_list("seq", ["#f2f1ec", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
GROUPS = {"Luminal epithelial": "Luminal", "Seminal vesicle/ED epithelium": "SV/ED epithelium",
          "Basal epithelial": "Basal / club", "Club/hillock epithelial": "Basal / club", "Smooth muscle": "Smooth muscle",
          "Fibroblast": "Fibroblast", "Endothelial": "Endothelial", "Myeloid": "Immune", "Plasma cell": "Immune", "Mast cell": "Immune"}
GCOL = {"Luminal": "#2a78d6", "SV/ED epithelium": "#eb6834", "Basal / club": "#1baf7a", "Smooth muscle": "#eda100",
        "Fibroblast": "#e87ba4", "Endothelial": "#008300", "Immune": "#6250d6"}
UNRES = "#d6d5ce"

he = Image.open(X / f"he_{tag}.png"); hj = json.load(open(X / f"he_{tag}.json"))
ct = pd.read_parquet(X / f"core_{tag}_t3ct.parquet")
xy = ct.set_index("rna_cell")[["svs_x_ref", "svs_y_ref"]]
xy = pd.DataFrame({"px": (xy.svs_x_ref - hj["x0"]) / hj["ds"], "py": (xy.svs_y_ref - hj["y0"]) / hj["ds"]})
S = 1.6 * 1600 / max(he.size)          # marker size scaled to crop size


def frame(ax, title=None):
    ax.set_xlim(0, he.size[0]); ax.set_ylim(he.size[1], 0); ax.set_aspect("equal"); ax.axis("off")
    if title:
        ax.set_title(title, fontsize=6.5, pad=2)


def scalebar(ax, um=200):
    L = um / hj["um_per_px"]; x1 = he.size[0] * 0.95; y = he.size[1] * 0.96
    ax.plot([x1 - L, x1], [y, y], c=INK, lw=1.5, solid_capstyle="butt"); ax.text(x1 - L / 2, y - he.size[1] * 0.02, f"{um} µm", ha="center", fontsize=5.5)


def smap(ax, d, col, title):
    d = d.join(xy, on="rna_cell", how="inner"); v = d[col].values
    lo, hi = np.nanpercentile(v, [1, 99]); o = np.argsort(v)
    ax.scatter(d.px.values[o], d.py.values[o], c=v[o], cmap=SEQ, vmin=lo, vmax=hi, s=S, lw=0, rasterized=True)
    frame(ax, title)


def r(a_, b_):
    m = np.isfinite(a_) & np.isfinite(b_); return np.corrcoef(a_[m], b_[m])[0, 1]


def save(fig, name):
    for e in ("png", "pdf"):
        fig.savefig(H / f"figures/{name}_{tag}.{e}", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---- T1 ----
t1 = pd.read_parquet(X / f"core_{tag}_t1.parquet")
fig, ax = plt.subplots(len(T1G), 2, figsize=(3.0, 1.5 * len(T1G)))
for i, g in enumerate(T1G):
    d = t1[t1.gene == g]
    smap(ax[i, 0], d, "measured", f"{g}, measured (WTx)")
    smap(ax[i, 1], d, "predicted", f"{g}, from 1K genes (r = {r(d.predicted.values, d.measured.values):.2f})")
scalebar(ax[-1, 1]); save(fig, "spatial_T1")

# ---- T2 ----
t2 = pd.read_parquet(X / f"core_{tag}_t2.parquet")
fig, ax = plt.subplots(len(T2M), 3, figsize=(4.5, 1.5 * len(T2M)))
for i, m in enumerate(T2M):
    d = t2[t2.marker == m]
    smap(ax[i, 0], d, "measured", f"{m} protein, measured")
    smap(ax[i, 1], d, "predicted", f"from transcriptome (r = {r(d.predicted.values, d.measured.values):.2f})")
    smap(ax[i, 2], d, "own_gene", f"own gene RNA (r = {r(d.own_gene.values, d.measured.values):.2f})")
scalebar(ax[-1, 2]); save(fig, "spatial_T2")

# ---- T3 ----
ex = pd.read_parquet(X / f"core_{tag}_t3ex.parquet")
fig, ax = plt.subplots(2, 4, figsize=(6.0, 3.1))
ax[0, 0].imshow(he); frame(ax[0, 0], "Same-section H&E"); scalebar(ax[0, 0])
d = ct.join(xy, on="rna_cell")
lab = ct.ref_type != "Unresolved"
acc = (ct.pred_type[lab] == ct.ref_type[lab]).mean()
for k, (col, ttl) in enumerate([("ref_type", "Cell type from RNA"), ("pred_type", f"Cell type from H&E ({acc:.0%} agree)")]):
    g = d[col].map(GROUPS); c = g.map(GCOL).fillna(UNRES).values
    if col == "pred_type":                       # predicted types shown only where an RNA label exists, for a fair comparison
        c = np.where(lab.values, c, UNRES)
    ax[0, k + 1].scatter(d.px, d.py, c=c, s=S, lw=0, rasterized=True); frame(ax[0, k + 1], ttl)
ax[0, 3].axis("off")
ax[0, 3].legend(handles=[Line2D([], [], marker="o", ls="", mfc=v, mec="none", ms=5, label=k) for k, v in GCOL.items()]
                + [Line2D([], [], marker="o", ls="", mfc=UNRES, mec="none", ms=5, label="Unresolved")],
                frameon=False, fontsize=6, loc="center left", handletextpad=0.2, labelspacing=0.5)
for j, g in enumerate(T3G):
    e = ex[ex.gene == g]
    smap(ax[1, 2 * j], e, "measured", f"{g}, measured (WTx)")
    smap(ax[1, 2 * j + 1], e, "predicted", f"{g}, from H&E (r = {r(e.predicted.values, e.measured.values):.2f})")
save(fig, "spatial_T3")
print("ok", tag, "| cells", len(ct), "| H&E-RNA type agreement", round(acc, 3))

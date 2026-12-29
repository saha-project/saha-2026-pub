#!/usr/bin/env python
"""Zoomed WTx vs 1K maps with cell segmentation polygons (PROS, one core).

Reads labels written by 06_spatial_1k_vs_wtx.py (same oracle mapping) and the CosMx RNA
cell boundaries (same pixel frame as obsm['global'], joined on 'cell'). Picks the W-um
window in the core with the largest type-vs-state agreement gap.
Usage: 07_spatial_zoom_segmentation.py [slide=A2] [core=6] [window_um=300]
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md

import sys
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle
sys.path.insert(0, str(Path(__file__).parent))
import importlib; s06 = importlib.import_module("06_spatial_1k_vs_wtx")

E = Path(SAHA_DATA_DIR, "analysis/E_pros_depth")
OUT = E / "out/a1/spatial"
PX = 0.12031
SLIDE = sys.argv[1] if len(sys.argv) > 1 else "A2"
CORE = float(sys.argv[2]) if len(sys.argv) > 2 else 6.0
W = float(sys.argv[3]) if len(sys.argv) > 3 else 300.0
MULTI = len(sys.argv) > 4 and sys.argv[4] == "multi"   # window may span FOVs (wider view)
LW = 0.25 * min(1.0, 300.0 / W)


def pick_window(d):
    """Grid of W windows (W/8 step) lying wholly inside one FOV, >= 10 um from its edges, so
    no FOV boundary crosses the view; best type_acc - state_acc with >= 250 resolved cells."""
    k = d[d.ref_type != "Unresolved"]
    best, bw = -9, None
    groups = [("multi", d)] if MULTI else d.groupby("fov")
    for f, df in groups:
      for x0 in np.arange(df.x.min() + 10, df.x.max() - 10 - W + 1e-6, W / 8):
        for y0 in np.arange(df.y.min() + 10, df.y.max() - 10 - W + 1e-6, W / 8):
            m = k[(k.x >= x0) & (k.x < x0 + W) & (k.y >= y0) & (k.y < y0 + W)]
            if len(m) < 250: continue
            sc = (m.ref_type == m.type_1k).mean() - (m.ref_state == m.state_1k).mean() + 0.01 * m.ref_state.nunique()
            if sc > best: best, bw = sc, (x0, y0, f)
    return bw


def polys(ax, g, col, cmap, title, x0, y0):
    verts = [np.c_[(np.asarray(p.exterior.xy[0]) * PX - x0), (np.asarray(p.exterior.xy[1]) * PX - y0)]
             for p in g.geometry]
    fc = [cmap.get(v, s06.GREY) for v in g[col]]
    ax.add_collection(PolyCollection(verts, facecolors=fc, edgecolors="k", linewidths=LW))
    ax.set_xlim(0, W); ax.set_ylim(W, 0); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=9)


def main():
    lab = pd.read_parquet(OUT / "spatial_labels_wtx_vs_1k.parquet")
    lab = lab.join(pd.read_parquet(E / "out/a1/cell_labels.parquet", columns=["fov"]))
    d = lab[(lab.slide == SLIDE) & (lab.Core_ID == CORE)].copy()
    x0, y0, fov = pick_window(d)
    print(f"window x0={x0:.0f} y0={y0:.0f} um, W={W}, inside FOV {fov}", flush=True)

    shp = gpd.read_parquet(f"{s06.EX}/SAHA_CosMx_PROS_{SLIDE}.zarr/shapes/rna_cell_boundaries/shapes.parquet")
    shp.index = SLIDE + "_" + shp["cell"].astype(str)
    b = shp.cx[(x0 - 30) / PX:(x0 + W + 30) / PX, (y0 - 30) / PX:(y0 + W + 30) / PX]
    g = b.join(lab, how="inner")                 # cells that passed QC carry labels
    other = b.loc[~b.index.isin(g.index)]        # filtered cells: outline only
    if not MULTI: assert (k_fov := g.loc[g.geometry.centroid.x.between(x0 / PX, (x0 + W) / PX) & g.geometry.centroid.y.between(y0 / PX, (y0 + W) / PX), "fov"]).nunique() == 1, f"window spans FOVs {set(k_fov)}"
    print(f"{len(g)} labelled polygons, {len(other)} unlabelled (QC-filtered)", flush=True)
    assert len(g) > 100, "boundary/label join failed"
    ok = g.ref_type != "Unresolved"
    g["type_m"] = np.where(~ok, "u", np.where(g.ref_type == g.type_1k, "agree", "disagree"))
    g["state_m"] = np.where(~ok, "u", np.where(g.ref_state == g.state_1k, "agree", "disagree"))
    k = g[ok & g.geometry.centroid.x.between(x0 / PX, (x0 + W) / PX) & g.geometry.centroid.y.between(y0 / PX, (y0 + W) / PX)]

    sbt = lab[lab.ref_type != "Unresolved"].groupby("ref_type").ref_state.unique().to_dict()
    SCOL = s06.state_colors(sbt); MCOL = {"agree": "#d9d9d9", "disagree": "#b22234"}

    fig = plt.figure(figsize=(14, 8.2))
    gs = fig.add_gridspec(2, 4, width_ratios=[0.8, 1, 1, 1])
    ov = fig.add_subplot(gs[:, 0])
    ov.scatter(d.x, d.y, c=[s06.TYPE_COL.get(v, s06.GREY) for v in d.ref_type], s=0.6, linewidths=0, rasterized=True)
    ov.add_patch(Rectangle((x0, y0), W, W, fill=False, ec="k", lw=1.2))
    ov.set_aspect("equal"); ov.invert_yaxis(); ov.axis("off"); ov.set_title(f"PROS {SLIDE} core {int(CORE)} (WTx types)\nbox: {'window across FOVs ' + ','.join(map(str, sorted(set(k.fov)))) if MULTI else f'window in FOV {fov}'}", fontsize=9)
    ax = [[fig.add_subplot(gs[r, c]) for c in (1, 2, 3)] for r in (0, 1)]
    for a in (ax[0][0], ax[0][1], ax[0][2], ax[1][0], ax[1][1], ax[1][2]):
        verts = [np.c_[np.asarray(p.exterior.xy[0]) * PX - x0, np.asarray(p.exterior.xy[1]) * PX - y0] for p in other.geometry]
        a.add_collection(PolyCollection(verts, facecolors="none", edgecolors="#bbbbbb", linewidths=LW))
    polys(ax[0][0], g, "ref_type", s06.TYPE_COL, "WTx (18,935 genes): cell type", x0, y0)
    polys(ax[0][1], g, "type_1k", s06.TYPE_COL, "1K panel subset: cell type", x0, y0)
    polys(ax[0][2], g, "type_m", MCOL, f"disagree (red): {(k.ref_type != k.type_1k).mean():.0%} of cells", x0, y0)
    polys(ax[1][0], g, "ref_state", SCOL, "WTx: cell state", x0, y0)
    polys(ax[1][1], g, "state_1k", SCOL, "1K panel subset: cell state", x0, y0)
    polys(ax[1][2], g, "state_m", MCOL, f"disagree (red): {(k.ref_state != k.state_1k).mean():.0%} of cells", x0, y0)
    a = ax[1][0]; sb = 50 if W <= 400 else 100; m = W * 0.03
    a.plot([W - m - sb, W - m], [W - m, W - m], "k", lw=2.5, solid_capstyle="butt")
    a.text(W - m - sb / 2, W - m - W * 0.02, f"{sb} µm", ha="center", fontsize=7, bbox=dict(fc="white", ec="none", pad=0.5))

    th = [plt.Line2D([], [], marker="s", ls="", color=s06.TYPE_COL[t], label=t) for t in s06.TYPE_COL if t in set(g.ref_type)]
    th += [plt.Line2D([], [], marker="s", ls="", color=s06.GREY, label="Unresolved (WTx)"),
           plt.Line2D([], [], marker="s", ls="", mfc="none", mec="#bbbbbb", label="QC-filtered cell")]
    fig.legend(handles=th, loc="upper left", bbox_to_anchor=(0.2, 0.02), ncol=4, fontsize=7, frameon=False,
               title="Cell type; states are shades of their type's colour", title_fontsize=7)
    ks = sorted(set(k.ref_state) | set(k.state_1k) - {"Unresolved"}, key=lambda x: (lab.ref_type[lab.ref_state == x].iat[0], x))
    fig.legend(handles=[plt.Line2D([], [], marker="s", ls="", color=SCOL[s], label=s) for s in ks],
               loc="upper left", bbox_to_anchor=(0.2, -0.07), ncol=3, fontsize=6.5, frameon=False)
    fig.suptitle(f"Same cells and segmentation, WTx vs 1K-gene subset ({W:.0f} µm window, n = {len(k):,} resolved cells)", fontsize=10)
    fig.tight_layout()
    stem = OUT / (f"spatial_zoom_seg_{SLIDE}_core{int(CORE)}" + (f"_multiFOV_{W:.0f}um" if MULTI else ""))
    fig.savefig(f"{stem}.png", dpi=300, bbox_inches="tight"); fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    print("wrote", stem, flush=True)


if __name__ == "__main__":
    main()

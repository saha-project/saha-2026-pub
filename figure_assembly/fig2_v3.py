"""Figure 2 (r7; Figure 4 in v4, Figure 2 in v3): same block across platforms and panel sizes. E-F (1K subset vs WTx) are fig3_v3.a_ari / b_recovery.

Every panel is redrawn from source tables at its printed size (174 mm page). Sources are read-only:
  B  D_platform/source_data/saha/{2_gene_concordance,6_variance_components_per_gene}.csv
  C  E_pros_depth/results/a2/{per_core_cosmx_vs_xenium,core_by_core_rho_matrix,core_by_core_contrast_rho_matrix}.csv
  D  same prostate core (A2 core 8) on both platforms: panels/v3_src/A2_{cosmx_cells_core,xenium_cells}.parquet
     (E_pros_depth out/a2, Xenium registered into CosMx µm) + E_pros_depth/results/a2/per_core_cosmx_vs_xenium.csv
Fig 2 = same tissue on different platforms or gene panels. Cohort integration (IBD) is Figure 6; the old c1heavy UMAP is Figure S4.
Figure text says "sample" for the TMA cores (lead, v5); explanatory sentences live in legends/Fig2.md.
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, wilcoxon, false_discovery_control
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import style as S
import build_figures as bf
from supp2_v3 import ptxt  # r8: house P/q format (x 10^-n)

AN, PAN = bf.AN, bf.PAN
DP = AN / "D_platform/source_data"
EA = AN / "E_pros_depth/results/a2"
W = 168  # usable width, mm
GAP = 2


def save(fig, name):
    p = PAN / f"v3_F2_{name}.png"
    fig.savefig(p, dpi=400)  # no bbox_inches: keep the exact slot size so point sizes are true
    plt.close(fig)
    return p


def jit(n, w=.12, seed=0):
    return np.random.default_rng(seed).uniform(-w, w, n)


# ---------------------------------------------------------------- A design schematic
def panel_a(w, h):
    """r7b: sample lists moved to the legend (designer); names, platforms and shared genes only."""
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    rows = [("Healthy reference  → B", "CosMx 1K", "Xenium 377", "121 shared genes"),
            ("WTx prostate  → C–G", "CosMx WTx", "Xenium 5K", "4,921 shared genes")]
    cols = [S.PLATFORM_COL["CosMx 1K"], S.PLATFORM_COL["CosMx WTx"]]
    xcols = [S.PLATFORM_COL["Xenium 377"], S.PLATFORM_COL["Xenium 5K"]]
    ax.text(1, h - 2.5, "Same blocks, adjacent sections", fontsize=7, weight="bold", va="center")
    rh = (h - 5) / 2
    for i, (name, cx, xx, genes) in enumerate(rows):
        top = h - 5 - rh * i
        ax.text(1, top - 2.5, name, fontsize=7, weight="bold", va="center")
        yc = top - rh / 2 - 0.5
        bx = 2  # TMA icon: a block with samples
        ax.add_patch(FancyBboxPatch((bx, yc - 4), 9, 8, boxstyle="round,pad=0.3,rounding_size=1", fc="#f2efe9", ec="0.5", lw=.5))
        for dx in (2.2, 4.5, 6.8):
            for dy in (-2, 0.5, 3):
                ax.add_patch(plt.Circle((bx + dx, yc - .5 + dy * .75), .8, fc="#d9b8c4", ec="none"))
        for lab, c, dy in [(cx, cols[i], 3.0), (xx, xcols[i], -3.0)]:
            ax.annotate("", (bx + 15, yc + dy), (bx + 9.8, yc), arrowprops=dict(arrowstyle="-|>", lw=.6, color="0.35",
                                                                              mutation_scale=5))
            ax.add_patch(FancyBboxPatch((bx + 15.5, yc + dy - 2), 19, 4, boxstyle="round,pad=0.2,rounding_size=.8",
                                        fc=c, ec="none"))
            ax.text(bx + 25, yc + dy, lab, fontsize=6.5, color="k" if lab in ("CosMx 1K", "Xenium 377") else "white",
                    ha="center", va="center", weight="bold")
        ax.text(bx + 25, yc - 7, genes, fontsize=6.5, ha="center", va="center", color=S.NEUTRAL)
    return save(fig, "A_design")


# ---------------------------------------------------------------- B per-gene offsets + variance components
VC = AN / "D_platform/variance_centered"
VC_COL = {"raw": "#d9d9d9", "centered": "#636363", "removed": "white"}  # neutral: before / after per-gene centering
VC_HATCH = "////"  # r8: platform offset removed by centering, drawn hatched on the raw-total scale


def vc_paired(ax, cohort, comps, mean_x=1.03):
    """Paired horizontal boxes per variance term, raw vs per-gene centered, both as a share of the RAW per-gene
    variance (r8, lead: the removed offset stays visible). In the platform row the centered box is the offset
    removed by centering (hatched, frac_total_var_removed); the other terms visibly do not change.
    Source: variance_centered/variance_components_raw_vs_centered_{cohort}.csv (type I SS, see its REPORT.md)."""
    vc = pd.read_csv(VC / f"variance_components_raw_vs_centered_{cohort}.csv")
    for i, (k, _) in enumerate(comps):
        for dy, kind in [(-.2, "raw"), (.2, "centered")]:
            rm = kind == "centered" and k == "platform"
            col = "frac_total_var_removed" if rm else (f"raw_{k}" if kind == "raw" else f"centered_{k}_of_raw_total")
            v = vc[col].dropna().values
            bp = ax.boxplot([v], positions=[i + dy], vert=False, widths=.34, patch_artist=True, showfliers=False,
                            medianprops=dict(color="k", lw=.8), whiskerprops=dict(lw=.5), capprops=dict(lw=.5))
            bp["boxes"][0].set(facecolor=VC_COL["removed" if rm else kind], edgecolor="0.3", linewidth=.5,
                               hatch=VC_HATCH if rm else None)
            ax.scatter(v, i + dy + jit(len(v), .1, i), s=1.2, color="k", alpha=.45, lw=0, zorder=3)
            ax.text(mean_x, i + dy, f"{v.mean():.2f}", va="center", fontsize=6.5, transform=ax.get_yaxis_transform(),
                    color="k" if kind == "centered" else "0.4")
    ax.set_yticks(range(len(comps)), [l for _, l in comps]); ax.invert_yaxis()
    ax.set_ylim(len(comps) - .45, -.45)
    ax.set_xlim(0, 1); ax.set_xticks([0, .5, 1]); ax.set_xlabel("fraction of raw variance per gene")
    ax.text(mean_x, -.5, "mean", fontsize=6.5, transform=ax.get_yaxis_transform(), va="bottom")
    rem = vc.frac_total_var_removed.mean()
    print(f"  VC {cohort}: centering removes {rem:.1%} of per-gene variance (mean over {len(vc)} genes)")
    return rem


def vc_legend(ax, **kw):
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc=VC_COL["raw"], ec="0.3", lw=.5, label="raw"),
                       Patch(fc=VC_COL["centered"], ec="0.3", lw=.5, label="centered"),
                       Patch(fc="white", ec="0.3", lw=.5, hatch=VC_HATCH, label="offset removed")],
              handlelength=1.2, handleheight=1.1, handletextpad=.3, borderaxespad=.1, labelspacing=.3, **kw)


def panel_b(w, h):
    g = pd.read_csv(DP / "saha/2_gene_concordance.csv")
    g = g[g.pair == "1K∩377"].copy()
    g["m"] = (g.mean_cosmx_lcpm + g.mean_xenium_lcpm) / 2
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))
    a = fig.add_axes([0.10, 0.2, 0.30, 0.63])
    b = fig.add_axes([0.62, 0.2, 0.31, 0.53])
    dis = g.systematic_discordant.astype(bool)
    a.scatter(g.m[~dis], g.centred_log2_ratio[~dis], s=6, color="0.7", lw=0)
    up = dis & (g.centred_log2_ratio > 0)
    dn = dis & (g.centred_log2_ratio < 0)
    a.scatter(g.m[up], g.centred_log2_ratio[up], s=8, color=S.OFFSET_COL["pos"], lw=0, label=f"positive offset ({up.sum()})")
    a.scatter(g.m[dn], g.centred_log2_ratio[dn], s=8, color=S.OFFSET_COL["neg"], lw=0, label=f"negative offset ({dn.sum()})")
    a.axhline(0, color="0.6", lw=.5)
    for y in (-2, 2):
        a.axhline(y, color="0.8", lw=.5, ls="--")
    lab = {"EPCAM": (-8, -11), "DST": (-20, 1), "PTPRC": (5, -8), "LY6D": (-4, 9), "PDCD1": (9, -4), "CD70": (10, 6)}
    for gene, off in lab.items():  # manual offsets: adjustText left DST/EPCAM overlapping at this size
        r = g[g.gene == gene].iloc[0]
        a.annotate(gene, (r.m, r.centred_log2_ratio), xytext=off, textcoords="offset points", fontsize=6,
                   arrowprops=dict(arrowstyle="-", lw=.4, color="0.4", shrinkA=0, shrinkB=1))
    a.set_xlabel("mean log CPM, both platforms")
    a.set_ylabel("Xenium/CosMx\nlog2, centered")
    a.legend(loc="lower right", handletextpad=.1, borderaxespad=0, fontsize=6); a.set_ylim(-6.8, 5.6); a.set_yticks([-4, -2, 0, 2, 4])
    a.set_title(f"Per-gene platform offsets ({len(g)} genes)", loc="left")
    comps = [("organ", "organ"), ("core_within_organ", "sample | organ"), ("platform", "platform"),
             ("core_x_platform", "sample × platform"), ("residual_run", "run")]
    rem = vc_paired(b, "saha", comps)
    b.set_title("After per-gene centering, organ and sample\ndominate the remaining variance", loc="left", x=-.42, y=1.17)
    vc_legend(b, loc="lower left", bbox_to_anchor=(-.42, 1.0), ncol=3, fontsize=6.5, columnspacing=.8)
    return save(fig, "B_offsets")


# ---------------------------------------------------------------- C depth tier
def same_vs_diff(d):
    """Per slide: each sample's same-sample rho minus the median of its own different-sample row (same CosMx
    sample vs every other Xenium sample); Wilcoxon signed-rank across samples (unit = sample). Returns {slide: (n, P, median diff)}."""
    out = {}
    for sl, g in d.groupby("slide"):
        same = g[g.matched].set_index("cosmx_core").rho
        diff = same - g[~g.matched].groupby("cosmx_core").rho.median().reindex(same.index)
        out[sl] = (len(diff), wilcoxon(diff).pvalue, diff.median())
    return out


def panel_c(w, h):
    pc = pd.read_csv(EA / "per_core_cosmx_vs_xenium.csv")
    raw = pd.read_csv(EA / "core_by_core_rho_matrix.csv")
    ctr = pd.read_csv(EA / "core_by_core_contrast_rho_matrix.csv")
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))
    axs = [fig.add_axes([x, 0.2, wd, 0.66]) for x, wd in [(0.075, 0.17), (0.32, 0.17), (0.555, 0.15), (0.85, 0.13)]]
    st = {k: same_vs_diff(d) for k, d in (("raw", raw), ("ctr", ctr))}
    ps = [st[k][sl][1] for k in st for sl in ("A2", "A3")]
    qs = dict(zip([(k, sl) for k in st for sl in ("A2", "A3")], false_discovery_control(ps)))  # BH over the 4 tests
    for k in st:
        for sl in ("A2", "A3"):
            n, pv, md = st[k][sl]
            print(f"  4C {k} {sl}: same - median(different) per sample, Wilcoxon signed-rank n = {n} samples, "
                  f"median diff {md:.3f}, P = {pv:.2g}, BH q = {qs[k, sl]:.2g}")
    for ax, key, d, ttl in [(axs[0], "raw", raw, "Raw profiles"), (axs[1], "ctr", ctr, "Per-gene centered")]:
        for i, sl in enumerate(["A2", "A3"]):
            ax.text(2 * i + .4, .75, ptxt(qs[key, sl]), ha="center", va="center", fontsize=6.5)
            for k, (m, c, lab) in enumerate([(True, S.NEUTRAL, "same sample"), (False, "0.75", "different sample")]):
                v = d[(d.slide == sl) & (d.matched == m)].rho
                x = 2 * i + k * .8
                if m:
                    ax.scatter(x + jit(len(v), .15, i), v, s=4, color=c, lw=0, label=lab if i == 0 else None, zorder=3)
                else:
                    vp = ax.violinplot([v], positions=[x], widths=.6, showextrema=False)
                    for b in vp["bodies"]:
                        b.set(facecolor=c, edgecolor="none", alpha=.9)
                    if i == 0:
                        ax.scatter([], [], marker="s", s=12, color=c, label=lab)
                ax.hlines(v.median(), x - .3, x + .3, color="k", lw=.9, zorder=4)
        ax.set_xticks([.4, 2.4], ["A2", "A3"])
        ax.axhline(0, color="0.6", lw=.5)
        ax.set_title(ttl, loc="left")
    axs[0].set_ylabel("Spearman ρ, pseudobulk\nCosMx WTx vs Xenium 5K")
    axs[1].set_ylabel("Spearman ρ,\nsample minus slide mean")
    axs[1].legend(loc="lower left", handletextpad=.1, borderaxespad=.2, fontsize=6)
    axs[0].set_ylim(-.45, .82); axs[1].set_ylim(-.45, .82)
    # composition per sample, prostate types grouped onto the shared lineage colors
    grp = {"Basal epithelial": "Epithelial", "Club/hillock epithelial": "Epithelial", "Luminal epithelial": "Epithelial",
           "Seminal vesicle/ED epithelium": "Epithelial", "Endothelial": "Endothelial", "Fibroblast": "Mesenchymal-Stromal",
           "Smooth muscle": "Mesenchymal-Stromal", "Myeloid": "Myeloid", "Mast cell": "Myeloid", "Plasma cell": "Lymphoid-Plasma"}
    nice = {"Epithelial": "epithelial (4 types)", "Mesenchymal-Stromal": "fibroblast, muscle", "Endothelial": "endothelial",
            "Myeloid": "myeloid, mast", "Lymphoid-Plasma": "plasma"}
    ax = axs[2]
    seen = set()
    for t, L in grp.items():
        ax.scatter(pc[f"cosmx_frac_{t}"], pc[f"xenium_frac_{t}"], s=3, color=S.LINEAGE_COL[L], lw=0,
                   label=nice[L] if L not in seen else None)
        seen.add(L)
    ax.plot([0, 1], [0, 1], color="0.5", lw=.5, ls=":")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([0, .5, 1]); ax.set_yticks([0, .5, 1])
    ax.set_xlabel("CosMx WTx fraction"); ax.set_ylabel("Xenium 5K fraction")
    med, n = pc.groupby("slide").composition_pearson.median(), pc.groupby("slide").size()
    ax.set_title("Composition (labels transferred)", loc="left")
    ax.text(.02, .98, "median r\n" + "\n".join(f"{sl} {med[sl]:.2f} (n = {n[sl]})" for sl in med.index),
            transform=ax.transAxes, ha="left", va="top", fontsize=6.5, linespacing=1.1)
    # r8: lineage key as in D (same groups, colors and names)
    label_free(axs[3])
    return save(fig, "C_depth_tier")


LF = AN / "E_pros_depth/label_free/pseudobulk_label_free.csv"


def label_free(ax):
    """r8: label-free check of C. Per-sample pseudobulk on shared genes, gene-centered within platform (no labels):
    is each CosMx sample's best-correlated Xenium sample its true partner? Source E_pros_depth/label_free (REPORT.md)."""
    d = pd.read_csv(LF)
    for i, sl in enumerate(["A2", "A3"]):
        g = d[d.slide == sl]
        top = g.loc[g.groupby("cosmx_core").centred_pearson.idxmax()]
        acc, n = (top.cosmx_core == top.xenium_core).mean(), len(top)
        same, diff = g[g.same].centred_pearson.median(), g[~g.same].centred_pearson.median()
        print(f"  2C label-free {sl}: partner is best match {acc:.0%} (n = {n} samples, chance {1 / n:.0%}); "
              f"median r same {same:.2f} vs different {diff:.2f}")
        ax.bar(i, acc, .6, color=S.NEUTRAL)
        ax.hlines(1 / n, i - .4, i + .4, color="0.5", lw=.8, ls="--")
        ax.text(i, acc + .03, f"{acc:.0%}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks([0, 1], ["A2", "A3"]); ax.set_xlim(-.6, 1.6)
    ax.set_ylim(0, 1); ax.set_yticks([0, .5, 1], ["0", "50", "100"])
    ax.set_ylabel("partner is best match (%)")
    ax.set_title("Label-free match", loc="left")


# ---------------------------------------------------------------- D same prostate core, both platforms
# A2 sample (TMA core) 8: composition r 0.97 (A2 median 0.96) and 98% of its in-FOV Xenium cells within 15 µm of a CosMx cell after
# registration, so it is a typical core, not the best one. Core 21 is Fig 1D. Cell tables (Xenium already in the
# CosMx µm frame via results/a2/A2_xenium_to_cosmx_um_affine.npy) are the Fig 1D copies in panels/v3_src/.
# v6: segmentation polygons. CosMx = rna_cell_boundaries of the Dropbox SpatialData copy (global px x 0.12031 µm/px,
# fitted to the cell table, rms 0.37 µm); Xenium = cell_boundaries of SAHA_XR_PROS_A2.zarr (Cayuga only, read-only copy),
# mapped into CosMx µm with the same affine and matched to A2_xenium_cells.parquet rows by centroid
# (median 0.14 µm, max 1.2 µm over all A2 cells). Core-8 subsets are cached in panels/v3_src/A2_core8_*_polygons.parquet.
D_CORE = "8"
D_ZOOM = (6850, 7851, 7050, 8051)  # µm box (x0, y0, x1, y1) shown as polygons. v7: chosen by a 25 µm-step scan of
# 200 µm boxes requiring, on BOTH platforms, epithelial >= 25%, fibroblast/muscle >= 20%, endothelial+immune >= 5%,
# ranked by min(lineage entropy) x min(polygon area coverage); 2nd-ranked distinct region (1st looked emptier). Was 7180, 7930.
D_GROUP = {"Luminal epithelial": "Epithelial", "Club/hillock epithelial": "Epithelial", "Basal epithelial": "Epithelial",
           "Seminal vesicle/ED epithelium": "Epithelial", "Fibroblast": "Mesenchymal-Stromal",
           "Smooth muscle": "Mesenchymal-Stromal", "Endothelial": "Endothelial", "Myeloid": "Myeloid",
           "Mast cell": "Myeloid", "Plasma cell": "Lymphoid-Plasma", "Unresolved": "Mixed"}
D_ORDER = ["Epithelial", "Mesenchymal-Stromal", "Endothelial", "Myeloid", "Lymphoid-Plasma"]
D_NAME = {"Epithelial": "epithelial", "Mesenchymal-Stromal": "fibroblast, muscle", "Endothelial": "endothelial",
          "Myeloid": "myeloid, mast", "Lymphoid-Plasma": "plasma", "Mixed": "unresolved (CosMx)"}
CX_ZARR = Path(f"{SAHA_DATA_DIR}/release_v2/export/"
               "SAHA_CosMx_PROS_A2.zarr/shapes/rna_cell_boundaries/shapes.parquet")
XEN_SHAPES = f"{SAHA_DATA_DIR}/release_v2/zarr/SAHA_XR_PROS_A2.zarr/shapes/cell_boundaries/shapes.parquet"


def core_polygons(xen_local=None):
    """(cosmx, xenium) GeoDataFrames of core-8 cell polygons in CosMx µm with a 'major' column. Cached; to rebuild,
    copy XEN_SHAPES locally (read-only) and pass its path."""
    import geopandas as gpd
    from shapely import affinity
    src = PAN / "v3_src"
    fc, fx = src / "A2_core8_cosmx_polygons.parquet", src / "A2_core8_xenium_polygons.parquet"
    if fc.exists() and fx.exists():
        return gpd.read_parquet(fc), gpd.read_parquet(fx)
    c = pd.read_parquet(src / "A2_cosmx_cells_core.parquet")
    c = c[c.core.astype(str) == D_CORE]
    g = gpd.read_parquet(CX_ZARR).set_index("cell")
    gc = gpd.GeoDataFrame({"major": c.major.values}, geometry=g.geometry.reindex(c.index.str.replace("A2_", "", n=1)).values)
    gc["geometry"] = gc.geometry.apply(lambda p: affinity.scale(p, 0.12031, 0.12031, origin=(0, 0)))
    x = pd.read_parquet(src / "A2_xenium_cells.parquet")
    keep = (x.core.astype(str) == D_CORE) & (x.fov >= 0)
    A = np.load(EA / "A2_xenium_to_cosmx_um_affine.npy")
    gx = gpd.read_parquet(xen_local).geometry
    gx = gx.apply(lambda p: affinity.affine_transform(p, [A[0, 0], A[0, 1], A[1, 0], A[1, 1], A[0, 2], A[1, 2]]))
    d, i = cKDTree(np.c_[gx.centroid.x, gx.centroid.y]).query(x.loc[keep, ["x_um", "y_um"]].values)
    assert d.max() < 2 and len(set(i)) == len(i)  # cell table is QC-filtered: match each cell to its polygon by centroid
    gx = gpd.GeoDataFrame({"major": x.major[keep].values}, geometry=gx.iloc[i].values)
    gc.to_parquet(fc); gx.to_parquet(fx)
    return gc, gx


def poly_ax(ax, gdf, face=None, edge="none", lw=0, alpha=1, z=1):
    from matplotlib.collections import PolyCollection
    verts = [np.asarray(p.exterior.coords) for p in gdf.geometry]
    pc = PolyCollection(verts, facecolors=face if face is not None else "none", edgecolors=edge, linewidths=lw,
                        alpha=alpha, zorder=z, rasterized=True)
    ax.add_collection(pc)


def lin_col(gdf):
    return gdf.major.map(D_GROUP).map(S.LINEAGE_COL).values


def panel_d(w, h):
    src = PAN / "v3_src"
    c = pd.read_parquet(src / "A2_cosmx_cells_core.parquet")
    x = pd.read_parquet(src / "A2_xenium_cells.parquet")
    x = x[(x.core.astype(str) == D_CORE) & (x.fov >= 0)]  # in-FOV, as the table
    nn, _ = cKDTree(c[["x_um", "y_um"]].values).query(x[["x_um", "y_um"]].values)  # vs every A2 CosMx cell (summary.json)
    c = c[c.core.astype(str) == D_CORE]
    pc = pd.read_csv(EA / "per_core_cosmx_vs_xenium.csv")
    allr = pc[pc.slide == "A2"].composition_pearson
    row = pc[(pc.slide == "A2") & (pc.core.astype(str) == D_CORE)].iloc[0]
    types = [t for t in D_GROUP if t != "Unresolved"]
    fc = c.major.value_counts().reindex(types).fillna(0); fx = x.major.value_counts().reindex(types).fillna(0)
    assert (len(c), len(x)) == (row.n_cosmx, row.n_xenium) and abs(pearsonr(fc, fx)[0] - row.composition_pearson) < 1e-6
    gc, gx = core_polygons()
    assert (len(gc), len(gx)) == (len(c), len(x))
    x0, y0, x1, y1 = c.x_um.min() - 15, c.y_um.min() - 15, c.x_um.max() + 15, c.y_um.max() + 15
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))

    def ax_mm(x, y, ww, hh):
        return fig.add_axes([x / w, y / h, ww / w, hh / h])
    # top row: whole sample, cell polygons filled by lineage
    mw = 49
    mh = mw * (y1 - y0) / (x1 - x0)
    yb = h - 5 - mh
    for k, (d, gd, ttl, col) in enumerate([(c, gc, f"CosMx WTx, {len(c):,} cells", S.COSMX),
                                           (gx, gx, f"Xenium 5K, {len(x):,} cells", S.XENIUM)]):
        ax = ax_mm(k * (mw + 3), yb, mw, mh)
        poly_ax(ax, gd, face=lin_col(gd))
        ax.add_patch(plt.Rectangle(D_ZOOM[:2], D_ZOOM[2] - D_ZOOM[0], D_ZOOM[3] - D_ZOOM[1], fill=False, lw=.7, ec="k", zorder=5))
        ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(ttl, loc="left", color=col, weight="bold", pad=2)
        if k == 0:
            ax.plot([x1 + 15, x1 + 15], [y1 - 250, y1], color="k", lw=1.2, clip_on=False)
            ax.text(x1 + 30, y1 - 125, "250 µm", va="center", rotation=90, fontsize=6.5)
    # right column: title, composition, lineage key
    bx = 2 * mw + 3 + 14
    fig.text((bx - 12) / w, (h - .5) / h, f"Prostate sample A2-8\ncomposition r = {row.composition_pearson:.2f}",
             fontsize=7, va="top", linespacing=1.15, weight="bold")
    b = ax_mm(bx, h - 17, w - bx - 3, 6)
    for i, d in enumerate([c, x]):
        f = d.major.map(D_GROUP).value_counts().reindex(D_ORDER).fillna(0)
        f = f / f.sum(); left = 0
        for t in D_ORDER:
            b.barh(i, f[t], left=left, color=S.LINEAGE_COL[t], height=.75, lw=0); left += f[t]
    b.set_yticks([0, 1], ["CosMx", "Xenium"]); b.invert_yaxis(); b.set_xlim(0, 1); b.set_xticks([0, .5, 1])
    b.set_xlabel("fraction of cells", labelpad=1)
    for k, t in enumerate(D_ORDER + ["Mixed"]):
        yy = h - 25 - k * 2.8
        fig.text((bx - 12) / w, yy / h, "■", color=S.LINEAGE_COL[t], fontsize=8, va="center")
        fig.text((bx - 9) / w, yy / h, D_NAME[t], fontsize=6.5, va="center")
    # bottom row: the box at cell scale
    zs, zy, gap = 33, 2.5, 4
    zb = [(gc, "CosMx cells", S.COSMX), (gx, "Xenium cells", S.XENIUM)]
    inbox = lambda gd: gd[gd.centroid.x.between(D_ZOOM[0] - 20, D_ZOOM[2] + 20) & gd.centroid.y.between(D_ZOOM[1] - 20, D_ZOOM[3] + 20)]
    axs = [ax_mm(k * (zs + gap), zy, zs, zs) for k in range(3)]
    for ax, (gd, ttl, col) in zip(axs, zb):
        gd = inbox(gd)
        poly_ax(ax, gd, face=lin_col(gd), edge="white", lw=.25)
        ax.set_title(ttl, loc="left", color=col, weight="bold", pad=2)
    ov = axs[2]
    for gd, col, z in [(gx, S.XENIUM, 1), (gc, S.COSMX, 2)]:
        poly_ax(ov, inbox(gd), edge=col, lw=.5, z=z)
    ov.set_title("Outlines overlaid", loc="left", pad=2)
    from matplotlib.lines import Line2D
    ov.legend(handles=[Line2D([], [], color=S.COSMX, lw=1, label="CosMx"), Line2D([], [], color=S.XENIUM, lw=1, label="Xenium")],
              loc="lower right", ncol=2, fontsize=6.5, handlelength=1, handletextpad=.3, columnspacing=.6, borderpad=.25,
              borderaxespad=.2, frameon=True, facecolor="white", edgecolor="none", framealpha=.9).set_zorder(10)
    for ax in axs:
        ax.set_xlim(D_ZOOM[0], D_ZOOM[2]); ax.set_ylim(D_ZOOM[3], D_ZOOM[1]); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_linewidth(.6)
    axs[0].plot([D_ZOOM[0] + 10, D_ZOOM[0] + 60], [D_ZOOM[3] - 10] * 2, color="k", lw=1.5, zorder=6)
    axs[0].text(D_ZOOM[0] + 35, D_ZOOM[3] - 14, "50 µm", ha="center", va="bottom", fontsize=6.5, zorder=6,
                bbox=dict(fc="white", ec="none", pad=.3, alpha=.8))
    # nearest-neighbor distance, Xenium cell -> CosMx cell
    hx = 3 * (zs + gap) + 8
    ha = ax_mm(hx, zy + 8.5, w - hx - 2, zs - 11.5)
    ha.hist(nn, bins=np.arange(0, 41, 1.5), color=S.XENIUM, lw=0)
    ha.axvline(15, color="0.4", ls="--", lw=.6)
    ha.set_xlabel("Xenium cell to nearest\nCosMx cell (µm)"); ha.set_ylabel("Xenium cells")
    ha.set_title(f"{(nn <= 15).mean():.0%} within 15 µm", loc="left", pad=2)
    print(f"  4D A2-8 composition r = {row.composition_pearson:.3f} (10 types); A2 median {allr.median():.3f} "
          f"(n = {len(allr)}); Xenium within 15 um of CosMx {(nn <= 15).mean():.3f}; median NN {np.median(nn):.2f} um")
    return save(fig, "D_prostate_overlap")



# ---- G: WTx vs 1K subset on the same segmented cells ------------------------------------------
# Window (A2 core 6, 300 um, wholly inside FOV 64) chosen on Cayuga by E_pros_depth/scripts/07_spatial_zoom_segmentation.py
# (largest type-vs-state agreement gap) and exported with 08_export_zoom_window.py; labels from 06_spatial_1k_vs_wtx.py
# (1K Leiden r1.0 / r2.0 clusters mapped to their majority WTx type / state, the Figure 2F oracle).
G_WIN = AN / "E_pros_depth/results/a1/spatial/window_A2_x7012_y4404_W300.parquet"
G_W_UM = 300.0
G_TYPE_COL = {
    "Luminal epithelial": "#1f77b4", "Basal epithelial": "#9467bd", "Club/hillock epithelial": "#17becf",
    "Seminal vesicle/ED epithelium": "#bcbd22", "Smooth muscle": "#d62728", "Fibroblast": "#ff7f0e",
    "Endothelial": "#e377c2", "Plasma cell": "#2ca02c", "Mast cell": "#8c564b", "Myeloid": "#7f7f7f"}
G_SHORT = {"Luminal epithelial": "luminal", "Basal epithelial": "basal", "Club/hillock epithelial": "club/hillock",
           "Seminal vesicle/ED epithelium": "SV/ED", "Smooth muscle": "smooth muscle", "Fibroblast": "fibroblast",
           "Endothelial": "endothelial", "Plasma cell": "plasma", "Mast cell": "mast", "Myeloid": "myeloid"}
G_GREY, G_AGREE, G_DIS = "#e6e6e6", "#d9d9d9", "#b22234"


def g_state_colors(states_by_type):
    """Each state = a shade of its type's hue, so states merged by the 1K panel read as one flat colour."""
    import colorsys
    from matplotlib.colors import to_rgb
    out = {}
    for t, sts in states_by_type.items():
        hh, _, ss = colorsys.rgb_to_hls(*to_rgb(G_TYPE_COL[t]))
        for i, x in enumerate(sorted(sts)):
            out[x] = colorsys.hls_to_rgb(hh, 0.5 if len(sts) == 1 else 0.28 + 0.44 * i / (len(sts) - 1), ss)
    return out


def panel_g(w, h):
    import geopandas as gpd
    from matplotlib.collections import PolyCollection
    from matplotlib.lines import Line2D
    g = gpd.read_parquet(G_WIN)
    ok = g.ref_type != "Unresolved"
    cen = g.geometry.centroid
    k = g[ok & cen.x.between(0, G_W_UM) & cen.y.between(0, G_W_UM)]
    ref = pd.read_parquet(AN / "E_pros_depth/results/a1/ref_types.parquet")
    scol = g_state_colors(ref[ref.ref_type != "Unresolved"].groupby("ref_type").ref_state.unique().to_dict())
    verts = [np.asarray(p.exterior.coords)[:, :2] for p in g.geometry]
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.27], hspace=0.06, wspace=0.05,
                          left=0.065, right=0.995, top=0.95, bottom=0.0)
    rows = [("cell type", "ref_type", "type_1k", G_TYPE_COL, (k.ref_type != k.type_1k).mean()),
            ("cell state\n(shades of type)", "ref_state", "state_1k", scol, (k.ref_state != k.state_1k).mean())]
    for r, (lab, cw, c1, cmap, dis) in enumerate(rows):
        mm = np.where(~ok, G_GREY, np.where(g[cw] == g[c1], G_AGREE, G_DIS))
        for c, (fc, ttl) in enumerate([([cmap.get(v, G_GREY) for v in g[cw]], "WTx"),
                                       ([cmap.get(v, G_GREY) for v in g[c1]], "1K subset"), (mm, "disagree")]):
            ax = fig.add_subplot(gs[r, c])
            ax.add_collection(PolyCollection(verts, facecolors=fc, edgecolors="k", linewidths=0.08))
            ax.set_xlim(0, G_W_UM); ax.set_ylim(G_W_UM, 0); ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.4)
            if r == 0:
                ax.set_title(ttl, fontsize=6, pad=1, color=G_DIS if c == 2 else "k")
            if c == 0:
                ax.set_ylabel(lab, fontsize=6.5, labelpad=1.5)
            if c == 2:
                ax.text(0.05, 0.92, f"{dis:.0%}", transform=ax.transAxes, ha="left", va="top", fontsize=6.5, zorder=10,
                        weight="bold", color=G_DIS, bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))
            if r == 1 and c == 0:
                ax.plot([G_W_UM - 70, G_W_UM - 20], [G_W_UM - 18] * 2, "k", lw=1.2, solid_capstyle="butt")
                ax.text(G_W_UM - 45, G_W_UM - 32, "50 µm", ha="center", fontsize=5, bbox=dict(fc="white", ec="none", pad=0.2))
    lg = fig.add_subplot(gs[2, :]); lg.axis("off")
    # light grey (WTx unresolved) is explained in the legend text: no room for a seventh key column
    th = [Line2D([], [], marker="s", ls="", ms=3, color=G_TYPE_COL[t], label=G_SHORT[t]) for t in G_TYPE_COL]
    lg.legend(handles=th, loc="upper left", ncol=5, fontsize=5, handletextpad=0.0, columnspacing=0.5,
              borderaxespad=0, bbox_to_anchor=(-0.075, 1.0), labelspacing=0.25)
    print(f"  2G A2 core 6 FOV 64, 300 um: {len(k)} resolved cells; 1K vs WTx disagree type {rows[0][4]:.3f}, "
          f"state {rows[1][4]:.3f}")
    return save(fig, "G_spatial_1k_vs_wtx")

def slot(ws, gap=GAP):
    """Turn relative widths into mm widths that fill the page row."""
    t = sum(ws)
    return [(W - gap * (len(ws) - 1)) * x / t for x in ws]


def spec():
    import fig3_v3 as F3  # 1K-vs-WTx panels (were Figure 3A-B in v3)
    # r9 (2026-12-05): G added beside E-F; heights A/B 46->41, E/F/G 42->46 keep the page at 204 mm unscaled
    (wa, wb) = slot([0.25, 0.75])
    ha = 41
    A, B = panel_a(wa, ha), panel_b(wb, ha)
    C = panel_c(W, 38)
    D = panel_d(W, 78)
    we, wf = 50, 42
    wg = W - 2 * GAP - we - wf
    hr = 46
    P = bf.P
    rows = [[P("A", A, w=wa), P("B", B, w=wb)], [P("C", C, w=W)], [P("D", D, w=W)],
            [P("E", F3.a_ari(we, hr, narrow=True), w=we, note="was 3A"),
             P("F", F3.b_recovery(wf, hr, narrow=True), w=wf, note="was 3B"),
             P("G", panel_g(wg, hr), w=wg, note="new r9")]]
    return {2: ("Per-gene platform offsets, cross-platform sample matching after centering, and a 1,000-gene subset that resolves cell types but not cell states", rows)}

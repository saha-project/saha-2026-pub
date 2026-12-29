"""Figure 4 (r7; Figure 3 in v4, Figure 5 in v3): histology <-> molecular composition (CONCH). spec() -> {4: (title, rows)}.
r7 order (reading order after the layout change): A pipeline + morphotype map (scale bars redrawn), B cluster
proportions, C morphotype UMAP + tiles, D histology vs omics,
E morphotype x lineage rho, F coupling vs imposed tile shift over the FOV-shuffle null (round 6: merges old F top
and the tile-shift control), G terms. In-sample CCA vs shuffle and held-out-slide CCA are Figure S7B, S7C (supp5_v3).

Crops of preprint Fig 2 are cut so the old lowercase letter falls OUTSIDE the crop (no letter masks);
the only blank is in panel G, where it removes the neighboring preprint 2i axis from the rectangle.
E and F are redrawn from G_conch tables at slot size.
"""
import json
import numpy as np
import pandas as pd
from PIL import Image
from scipy.cluster.hierarchy import leaves_list, linkage
import style
from style import panel_fig, ORGAN_COL, NULL
import build_figures as bf

Image.MAX_IMAGE_PIXELS = None
G = bf.AN / "G_conch"
FIG2 = bf.NAT / "Fig2.png"


def cut(name, src, box, blanks=()):
    """Crop `box` (source fractions) after whiting `blanks` (source fractions); save panels/<name>.png."""
    im = Image.open(src).convert("RGB")
    W, H = im.size
    for b in blanks:
        im.paste((255, 255, 255), (int(b[0] * W), int(b[1] * H), int(b[2] * W), int(b[3] * H)))
    im = im.crop((int(box[0] * W), int(box[1] * H), int(box[2] * W), int(box[3] * H)))
    p = bf.PAN / f"{name}.png"
    im.save(p)
    return p


SHORT = {"Mesenchymal-Stromal": "Mesenchymal", "Lymphoid-B": "B cell", "Lymphoid-T": "T cell", "Lymphoid-DC": "DC",
         "Lymphoid-Plasma": "Plasma cell", "Lymphoid-Other": "Other lymphoid"}


TILE_UM = 256 * 0.2628  # one CONCH tile: 256 px at 0.2628 um/px (G_conch REPORT; CeMM to confirm tile size)
SLIDE_SHORT = {"SAHA_HE_APE_A9_SJ01": "APE-1", "SAHA_HE_APE_A9_TAP03": "APE-2", "SAHA_HE_ILE_A1_SJ01": "ILE-1",
               "SAHA_HE_ILE_A1_TAP03": "ILE-2", "SAHA_HE_COL_A1_EC02": "COL-1", "SAHA_HE_COL_A1_SJ01": "COL-2",
               "SAHA_HE_COL_A1_TAP01": "COL-3"}


def f5a_pipeline(src, w, h):
    """A with corrected scale bars. The preprint crop's bars ('5 mm' main, '5 cm' inset) were drawn ~3.8x too long
    for their labels: the black grid on the main section is the CONCH tile grid (pitch 9.78 px = one 67.3-um tile),
    so the old '5 mm' bar (181 px) is ~1.2 mm. The inset is the slide overview at 1/5.75 of the main scale (its box
    = the main frame: 168 vs 955 px). Old bars + labels are whited out and redrawn: 1 mm (main, right map), 5 mm (inset)."""
    im = Image.open(src).convert("RGB")
    # 2026-11-23b: also white out the ~3.5-pt "Isomap1/2" axis labels and the unreadable Z-score key of the schematic
    # heatmap; the axis labels are redrawn at 6.5 pt below (the thumbnail is the Isomap of the original pipeline).
    for b in [(10, 75, 205, 135), (595, 40, 700, 90), (1488, 62, 1530, 210), (1895, 450, 2040, 497), (1895, 900, 2050, 975)]:
        im.paste((255, 255, 255), b)
    ppm_main = 9.78 / TILE_UM * 1000      # px per mm, left section (grid pitch 9.78 px)
    ppm_right = 9.65 / TILE_UM * 1000     # right morphotype map (dot pitch 9.65 px)
    ppm_inset = ppm_main / 5.75
    fig = style.plt.figure(figsize=(w * style.MM, h * style.MM))
    ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(np.asarray(im)); ax.set_axis_off()
    for x0, y0, mm, ppm, lab in [(16, 84, 1, ppm_main, "1 mm"), (615, 47, 5, ppm_inset, "5 mm"),
                                 (3060 - ppm_right, 985, 1, ppm_right, "1 mm")]:
        ax.plot([x0, x0 + mm * ppm], [y0, y0], color="k", lw=1.5, solid_capstyle="butt")
        below = y0 < 500  # top-edge bars (main, inset): label below the bar
        ax.text(x0 + mm * ppm / 2, y0 + 10 if below else y0 - 8, lab, ha="center", va="top" if below else "bottom", fontsize=7)
    ax.text(1455, 300, "Isomap 2", rotation=90, ha="center", va="center", fontsize=6.5)
    ax.text(2035, 492, "Isomap 1", ha="right", va="bottom", fontsize=6.5)
    p = bf.PAN / "v3_F5_A_pipeline_bars.png"
    fig.savefig(p, dpi=600); style.plt.close(fig)
    return p


def f4b_proportions(w, h, show=(0, 16, 5, 3)):
    """B (2026-11-23b): redrawn from the G_conch tile tables (7 sections, 18 morphotypes M0-M17) at slot size. The preprint
    2e raster it replaces came from an earlier 20-cluster run with five colon sections, so its numbers did not match
    the M0-M17 used in C, E-G. Heatmap: % of each organ's tiles per morphotype (mean over sections), columns clustered.
    Bars: four examples; bar = mean over sections, dots = sections (no error bars)."""
    import glob
    t = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(G / "mapped/SAHA_HE_*.tiles.parquet"))) if "HECR" not in f])
    t["organ"] = t.Slide.str.split("_").str[2]
    ps = t.groupby(["organ", "Slide"]).leiden.value_counts(normalize=True).mul(100).unstack(fill_value=0)
    m = ps.groupby(level=0).mean().loc[["ILE", "APE", "COL"]]
    m = m.iloc[:, leaves_list(linkage(m.values.T, "average"))]
    fig = style.plt.figure(figsize=(w * style.MM, h * style.MM))
    ax = fig.add_axes([10 / w, 1 - 12 / h, (w - 12) / w, 10.5 / h])
    im = ax.imshow(m.values, cmap="magma", vmin=0, vmax=15, aspect="auto")
    ax.set_yticks(range(3), m.index, fontsize=6.5)
    ax.set_xticks(range(m.shape[1]), [f"M{c}" for c in m.columns], rotation=90, fontsize=5.5)
    ax.tick_params(length=0, pad=1)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cax = fig.add_axes([(w - 22) / w, 1 - 19.6 / h, 13 / w, 1.2 / h])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[])
    cb.outline.set_linewidth(.4)
    fig.text((w - 22.6) / w, 1 - 19 / h, "0%", fontsize=6, ha="right", va="center")
    fig.text((w - 8.4) / w, 1 - 19 / h, "15%+", fontsize=6, ha="left", va="center")
    fig.text(10 / w, 1 - 19 / h, "% of organ's tiles", fontsize=6.5, va="center")
    bw = (w - 10 - 3 * 2.5) / 4
    for i, c in enumerate(show):
        a = fig.add_axes([(10 + i * (bw + 2.5)) / w, 6.5 / h, bw / w, (h - 30) / h])
        for j, og in enumerate(["ILE", "APE", "COL"]):
            v = ps.loc[og, c].values
            a.barh(j, v.mean(), color=ORGAN_COL[og], alpha=.55, height=.7)
            a.scatter(v, [j] * len(v), s=3, color=ORGAN_COL[og], lw=0, zorder=3)
        a.set_ylim(2.6, -.6); a.set_yticks(range(3), ["ILE", "APE", "COL"] if i == 0 else [], fontsize=6.5)
        a.set_title(f"M{c}", fontsize=6.5, pad=1); a.tick_params(labelsize=6, length=1.5, pad=1)
        a.xaxis.set_major_locator(style.plt.MaxNLocator(2, integer=True))
    fig.text(.5 + 5 / w, .2 / h, "% of section's tiles", ha="center", va="bottom", fontsize=6.5)
    p = bf.PAN / "v3_F5_D_cluster_proportion_redrawn.png"
    fig.savefig(p, dpi=600); style.plt.close(fig)
    return p


# C: example-tile numbers (box in crop px, morphotype) and the 0-17 key dot centres (crop px) of the preprint 2c crop
C_TILES = [((14, 38, 76, 104), 2), ((14, 612, 76, 680), 6), ((1588, 38, 1652, 104), 5), ((14, 1190, 76, 1256), 0),
           ((550, 1190, 632, 1256), 12), ((1066, 1190, 1142, 1256), 16), ((1578, 1190, 1656, 1256), 15)]


def f4c_relabel(src, w):
    """C (2026-11-23b): morphotype numbers on the example tiles and in the key re-set as M0-M17 at 6.5 pt."""
    im = np.asarray(Image.open(src).convert("RGB")).copy()
    H, W = im.shape[:2]
    y_key = int(1078 * 1.5785)
    cols = [tuple(im[y_key, int(x * 1.5785)] / 255) for x in
            [38, 108, 180, 252, 323, 395, 466, 537, 608, 680, 751, 822, 894, 966, 1037, 1108, 1179, 1251]]
    im[1650:, :2080] = 255
    for (x0, y0, x1, y1), _ in C_TILES:
        im[y0:y1, x0:x1] = 255
    h = w * (H + 60) / W
    fig = style.plt.figure(figsize=(w * style.MM, h * style.MM))
    ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(im, extent=(0, W, H, 0)); ax.set_xlim(0, W); ax.set_ylim(H + 60, 0)
    ax.set_axis_off()
    for (x0, y0, x1, y1), m in C_TILES:
        ax.text(x0 + 2, y0 + 2, f"M{m}", ha="left", va="top", fontsize=6.5,
                bbox=dict(fc="white", ec="none", pad=.6))
    step = 2040 / 9
    for i, c in enumerate(cols):  # two rows of nine
        x, y = 30 + (i % 9) * step, H - 75 + (i // 9) * 75
        ax.scatter(x, y, s=9, color=c, lw=0)
        ax.text(x + 25, y, f"M{i}", va="center", fontsize=6.5)
    p = bf.PAN / "v3_F5_B_morphotypes_relabeled.png"
    fig.savefig(p, dpi=600); style.plt.close(fig)
    return p


def f4d_tags(src, w):
    """D (2026-11-23b): the ~3.5-pt ILE/COL/APE tags re-set at 7 pt with the organ names."""
    im = np.asarray(Image.open(src).convert("RGB")).copy()
    H, W = im.shape[:2]
    tags = [(1095, 140, "ileum"), (1093, 833, "colon"), (1084, 1523, "appendix")]  # crop px (old tag start, mid-y)
    for x, y, _ in tags:
        im[y - 30:y + 30, x - 5:x + 90] = 255
    fig = style.plt.figure(figsize=(w * style.MM, w * H / W * style.MM))
    ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(im); ax.set_axis_off()
    for x, y, t in tags:
        ax.text(x + 8, y + 32, t, ha="left", va="center", fontsize=7, weight="bold")
    p = bf.PAN / "v3_F5_C_histology_vs_omics_tags.png"
    fig.savefig(p, dpi=600); style.plt.close(fig)
    return p


G_TERMS = ["T cells", "lymphoid aggregate", "villi", "B cells", "neutrophils", "lymphocytes", "lymphoid follicle",
           "immune cells", "paneth cells", "fibroblasts", "epithelial cells", "basal cells", "lamina propria", "mucosa",
           "submucosa", "goblet cell", "intestinal glands", "Brunner's glands", "seromucous glands", "colonic crypt",
           "dendritic cells", "endothelium", "muscle", "muscularis", "pericytes", "adipose tissue", "capillary",
           "extracellular matrix", "mesothelium", "glandular", "connective tissue", "serosa"]  # raster row order


G_COLS = [9, 0, 6, 7, 15, 12, 10, 14, 4, 16, 2, 1, 3, 17, 11, 8, 5, 13]  # raster column order (morphotypes)


def f5g_terms(src, w, h, top_mm, lab_mm=22):
    """G: preprint 2f term heatmap + term-class strip, with every label re-set at 6.5 pt (raster labels were ~5 pt).
    Raster geometry (crop px): heatmap x 526-1395 (18 columns), rows y 138-1684 (32), strip y 1769-1916 (3 rows).
    Kept: x 520-1500 (heatmap, dendrograms), y 0-1700 + 1765-1918 (heatmap, strip; the raster number row between them
    is cut). Dropped: raster labels/colorbar (re-drawn) and the cell-density / inter-morphotype distance triangle
    below the strip (moved to Figure S7D, s7d_density)."""
    im = np.asarray(Image.open(src).convert("RGB"))
    st = im[1765:1918, 520:1500].copy(); st[:, 1400 - 520:] = 255  # strip; old strip labels whited
    im = np.concatenate([im[:1700, 520:1500], st])
    im[:1700, :6] = 255  # raster row ticks
    H, W = im.shape[:2]
    iw = w - lab_mm; ih = iw * H / W
    fig = style.plt.figure(figsize=(w * style.MM, h * style.MM))
    y_top = h - (top_mm - 138 / H * ih)  # heatmap top sits top_mm below the panel top (aligned with E, F)
    ax = fig.add_axes([lab_mm / w, (y_top - ih) / h, iw / w, ih / h])
    ax.imshow(im, extent=(520, 520 + W, H, 0)); ax.set_axis_off()
    pitch, cw = (1684 - 138) / 32, (1395 - 526) / 18
    for i, t in enumerate(G_TERMS):
        ax.text(518, 138 + pitch * (i + .5), t, ha="right", va="center", fontsize=6.5, clip_on=False)
    sp = (1916 - 1769) / 3
    for i, t in enumerate(["epithelial", "connective", "immune"]):
        ax.text(518, 1704 + sp * (i + .5), t, ha="right", va="center", fontsize=6.5, clip_on=False, style="italic")
    for j, m in enumerate(G_COLS):
        ax.text(526 + cw * (j + .5), H + 8, f"M{m}", ha="center", va="top", rotation=90, fontsize=6.5, clip_on=False)
    # z-score colorbar (raster one cut), bottom left under the term labels
    yb = (y_top - ih) / h
    cax = fig.add_axes([2 / w, yb - 6 / h, (lab_mm - 5) / w, 1.4 / h])
    cb = fig.colorbar(style.plt.cm.ScalarMappable(style.plt.Normalize(-2, 2), style.DIV_CMAP), cax=cax,
                      orientation="horizontal", ticks=[-2, 0, 2])
    cb.ax.tick_params(labelsize=6.5, length=1.5, pad=1); cb.outline.set_linewidth(.4)
    cax.set_title("term enrichment (z)", fontsize=6.5, pad=2)
    p = bf.PAN / "v3_F5_G_terms_relabeled.png"
    fig.savefig(p, dpi=600); style.plt.close(fig)
    return p


def f5e_rho(w, h, top_mm=10):
    """Within-slide Spearman rho, morphotype (rows) x RNA lineage (cols), clustered; dot = BH q < 0.05."""
    d = pd.read_csv(G / "spearman_perFOV_withinslide_primary.csv")
    r = d.pivot(index="morphotype", columns="lineage", values="rho")
    q = d.pivot(index="morphotype", columns="lineage", values="q_BH")
    r = r.iloc[leaves_list(linkage(r.values, "average")), leaves_list(linkage(r.values.T, "average"))]
    q = q.loc[r.index, r.columns]
    fig, ax = panel_fig(w, h)
    im = ax.imshow(r.values, cmap=style.DIV_CMAP, vmin=-.8, vmax=.8, aspect="auto")
    yy, xx = np.where(q.values < 0.05)
    ax.scatter(xx, yy, s=2, color="k", lw=0)
    ax.set_xticks(range(r.shape[1]), [SHORT.get(c, c) for c in r.columns],
                  rotation=60, ha="right", rotation_mode="anchor", fontsize=6.5)
    ax.set_yticks(range(r.shape[0]), [f"M{m}" for m in r.index], fontsize=6.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_ylabel("CONCH morphotype")
    ax.set_title("Morphotypes track RNA lineages\n486 FOVs; dot, q < 0.05", fontsize=7)
    fig.subplots_adjust(left=.2, right=.97, top=1 - top_mm / h, bottom=.2)  # top aligned with F and G
    cax = fig.add_axes([.35, .035, .5, .012])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-.8, -.4, 0, .4, .8])
    cb.set_label("Spearman ρ", fontsize=7, labelpad=1); cb.ax.tick_params(labelsize=6.5)
    p = bf.PAN / "v3_F5_E_morphotype_lineage_rho.png"
    fig.savefig(p, dpi=600); style.plt.close(fig)
    return p


def shift_test(d):
    """Decline of mean best |rho| with imposed shift: exact Page trend test, slides = blocks (n = 7), shifts ordered
    0 < 100 < 250 < 500 < 1000 um, predicted decreasing; two-sided P = 2 x one-sided exact P (capped at 1)."""
    from scipy.stats import page_trend_test
    w = d.pivot(index="slide", columns="shift_um", values="mean_best_abs_rho").sort_index(axis=1)
    r = page_trend_test(w.values[:, ::-1], method="exact")  # reversed columns: increasing rank = decreasing shift
    return len(w), r.statistic, min(1., 2 * r.pvalue)


def best_rho(x, y):
    """Mean over lineages of the best |Spearman rho| with any morphotype (as 04_alignment_control.py)."""
    rx, ry = x.rank().values, y.rank().values
    rx, ry = rx - rx.mean(0), ry - ry.mean(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = rx.T @ ry / np.outer(np.sqrt((rx ** 2).sum(0)), np.sqrt((ry ** 2).sum(0)))
        return np.nanmean(np.nanmax(np.abs(r), 0))


def shuffle_null(nperm=1000):
    """Per-slide null for mean best |rho|: FOVs shuffled within slide (lineage rows permuted), 1,000x.
    Returns {slide: (observed, null array, empirical P)}; observed reproduces alignment_control_shift at 0 um."""
    X = pd.read_csv(G / "fov_morphotype_props_primary.csv", index_col=[0, 1])
    Y = pd.read_csv(G / "fov_lineage_props_primary.csv", index_col=[0, 1])
    rng = np.random.default_rng(0)
    out = {}
    for s in X.index.unique(0):
        x, y = X.loc[s], Y.loc[s]
        o = best_rho(x, y)
        nul = np.array([best_rho(x, y.iloc[rng.permutation(len(y))]) for _ in range(nperm)])
        out[s] = (o, nul, (1 + (nul >= o).sum()) / (1 + nperm))
    return out


def f5f_coupling(w, h, top_mm=10):
    """F: coupling (mean best |rho|) vs imposed H&E-tile shift, per slide, over the within-slide FOV-shuffle null band.
    (Held-out-slide CCA moved to Figure S7C, supp5_v3.s7c_heldout.)"""
    from scipy.stats import false_discovery_control
    from fig3_v3 import ptxt
    d = pd.read_csv(G / "alignment_control_shift.csv")
    d = d[~d.slide.str.contains("HECR")]  # cell-level sensitivity run duplicates COL EC02
    nl = shuffle_null()
    q = dict(zip(nl, false_discovery_control([v[2] for v in nl.values()])))
    for s, (o, nul, p_) in nl.items():
        print(f"  3F shuffle null {s}: obs {o:.3f}, null 95% {np.percentile(nul, 2.5):.3f}-{np.percentile(nul, 97.5):.3f}, "
              f"P = {p_:.3g}, BH q (7 slides) = {q[s]:.3g}")
    above = [s for s in nl if q[s] < .05]
    fig, a = panel_fig(w, h)
    fig.subplots_adjust(left=.27, right=.94, top=1 - top_mm / h, bottom=.095)
    # F: null band = envelope of the per-slide 95% shuffle intervals
    lo95 = min(np.percentile(v[1], 2.5) for v in nl.values()); hi95 = max(np.percentile(v[1], 97.5) for v in nl.values())
    a.axhspan(lo95, hi95, color=NULL, alpha=.3, lw=0)
    a.text(1000, lo95 + .01, "chance level\n(FOVs shuffled)", color="0.3", fontsize=6.5,
           ha="right", va="bottom")
    for sl, g in d.groupby("slide"):
        og = sl.split("_")[2]
        a.plot(g.shift_um, g.mean_best_abs_rho, marker="o", ms=1.8, lw=.8, color=ORGAN_COL[og], ls="-" if sl in above else "--")
    for og in ["APE", "ILE", "COL"]:
        a.plot([], [], color=ORGAN_COL[og], lw=.8, label=og)
    l1 = a.legend(fontsize=6.5, ncol=3, loc="upper right", handlelength=.9, columnspacing=.5, handletextpad=.3, borderaxespad=0)
    a.add_artist(l1)
    from matplotlib.lines import Line2D
    a.legend([Line2D([], [], color="0.3", lw=.8), Line2D([], [], color="0.3", lw=.8, ls="--")],
             ["above chance (q < 0.05)", "at chance"], fontsize=6.5, loc="upper right", bbox_to_anchor=(1, .955),
             handlelength=1.1, handletextpad=.3, borderaxespad=0)
    a.set_xlabel("H&E tiles shifted by (µm)", labelpad=1)
    a.set_ylabel("H&E–RNA coupling\n(mean best |ρ| over lineages)")
    a.set_xticks([0, 250, 500, 1000], ["0\nregistered", "250", "500", "1,000"]); a.set_xlim(-40, 1040); a.set_ylim(0, .9)
    n, L, p = shift_test(d)
    print(f"  3F tile shift: Page trend test (decreasing with shift), n = {n} slides x 5 shifts, L = {L:.0f}, two-sided P = {p:.2g}")
    a.text(-20, .02, f"decline with shift: {ptxt(p, 'P')}", fontsize=6.5, va="bottom")
    a.set_title(f"Histology–RNA link holds\nat neighborhood scale", fontsize=7, x=.42)
    p = bf.PAN / "v3_F5_F_coupling_shift.png"
    fig.savefig(p, dpi=600); style.plt.close(fig)
    return p


def spec():
    P = bf.P
    a = cut("v3_F5_A_pipeline", FIG2, (.026, .012, .632, .167))
    c = cut("v3_F5_C_histology_vs_omics", FIG2, (.652, .006, 1, .333), blanks=[(.64, 0, .668, .04), (.645, .3315, .672, .34)])  # old "c"
    b = cut("v3_F5_B_morphotypes", FIG2, (.029, .183, .648, .448))
    d = cut("v3_F5_D_cluster_proportion", FIG2, (.015, .455, .33, .6235), blanks=[(0, .45, .03, .473), (.302, .525, .34, .64), (.299, .54, .34, .57)])  # 2e labels
    # G: preprint 2f incl. its lower half (term-enrichment strip, density/distance triangle). The rectangle also
    # catches the right edge of preprint 2i (x < .763, y > .625) and the 'f' letter, so those are blanked.
    g = cut("v3_F5_G_terms", FIG2, (.655, .335, 1, .765), blanks=[(.6, .640, .763, .8), (.64, .32, .672, .352)])
    # r7 layout: A shares row 1 with the cluster-proportion panel (A ~37 mm tall, was ~56); the morphotype UMAP and
    # histology-vs-omics crops fill row 2 (~63 mm tall, was 40). Reading order therefore re-letters v5 B/C/D:
    # proportions = B (was D), morphotypes = C (was B), histology vs omics = D (was C); E-G unchanged.
    # E, F, G plotting areas start TOP mm below the row top. Usable height 208.5 mm = 37.3 + 63.2 + 108.
    h1 = 166 / (3.022 + 1.445); h2 = 166 / (1.805 + .823); hr = 208.5 - h1 - h2; TOP = 10
    a = f5a_pipeline(a, 3.022 * h1, h1)
    d = f4b_proportions(1.445 * h1, h1)
    b = f4c_relabel(b, 168 * 1.805 / 2.628)
    c = f4d_tags(c, 168 * .823 / 2.628)
    e = f5e_rho(52, hr, TOP)
    f = f5f_coupling(43, hr, TOP)
    g = f5g_terms(g, 69, hr, TOP)
    return {4: ("H&E morphology tracks cell composition at the scale of tissue neighborhoods", [
        [P("A", a, w=3.022 * h1), P("B", d, w=1.445 * h1)],
        [P("C", b, w=1.805), P("D", c, w=.823)],
        [P("E", e, w=52, h=hr), P("F", f, w=43, h=hr),
         P("G", g, w=69, h=hr, note="terms: CeMM verification pending")],
    ])}

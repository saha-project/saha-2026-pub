"""Supplementary Figures S7 (CONCH QC) and S9 (lymphoid-follicle detail; was S8 before v6), v3. spec() -> {"S7": ..., "S9": ...}.

Crops cut the old lowercase letters out (blanks only on white margin, checked visually); the
alignment-control panel is Figure 4F (fig5_v3.f5f_coupling); S7 = A tile QC, B in-sample CCA null, C held-out CCA, D density/distance (from 4G).
"""
import pandas as pd
import style
from style import panel_fig, ORGAN_COL
import build_figures as bf
from fig5_v3 import cut, FIG2, G
import fig6_v3 as F6

EXT4 = bf.NAT / "Ext_Fig4.png"


ZOOMS = {"APE-1": 2000, "ILE-1": 2000, "COL-1": 3000}  # r10 (r9 1200/1200/2000; r8 900/900/1500); r8 S7A zoom window widths (um)
MORPH_COL = ['#1f77b4', '#ff7f0e', '#279e68', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#b5bd61', '#17becf',
             '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94', '#f7b6d2', '#dbdb8d', '#9edae5']
# tab10 + light tab20 (sampled from the Figure 4C legend; M4 #9467bd) = the morphotype colours of the original UMAP (Figure 4C) and section map (4A, right)


def s7a_tiles(w, h):
    """Tiles inside CosMx FOVs, coloured by morphotype, on the CosMx cell cloud (grey) with FOV outlines; one map per
    slide at a common scale (organ per row). Same FOV assignment as G_conch scripts/03_fov_analysis.py fov_tables
    (nearest FOV centre, inside its cell bounding box); FOV counts are the analysed FOVs (>= 10 tiles, >= 100 cells)."""
    import numpy as np
    from scipy.spatial import cKDTree
    from matplotlib.patches import Rectangle
    from matplotlib.lines import Line2D
    from fig5_v3 import SLIDE_SHORT, TILE_UM
    M = G / "mapped"
    used = pd.read_csv(G / "fov_morphotype_props_primary.csv", index_col=[0, 1]).groupby(level=0).size()
    grid = {"APE-1": (0, 0), "APE-2": (0, 1), "ILE-1": (1, 0), "ILE-2": (1, 1),
            "COL-1": (2, 0), "COL-2": (2, 1), "COL-3": (2, 2)}
    data, full, axs = {}, {}, {}
    for sl, short in SLIDE_SHORT.items():
        t, c = pd.read_parquet(M / f"{sl}.tiles.parquet"), pd.read_parquet(M / f"{sl}.cells.parquet")
        box = c.groupby("fov").agg(x0=("x_um", "min"), x1=("x_um", "max"), y0=("y_um", "min"), y1=("y_um", "max"))
        _, j = cKDTree(np.c_[(box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2]).query(t[["x_um", "y_um"]].values)
        b = box.iloc[j]
        ins = ((t.x_um.values >= b.x0.values) & (t.x_um.values <= b.x1.values) &
               (t.y_um.values >= b.y0.values) & (t.y_um.values <= b.y1.values))
        data[short] = (t[ins], c.sample(min(len(c), 40000), random_state=0), box, used[sl])
        if short in ZOOMS:
            full[short] = c
    span = max(max(np.ptp(c.x_um), np.ptp(c.y_um)) for _, c, _, _ in data.values()) * 1.04
    fig = style.plt.figure(figsize=(w * style.MM, h * style.MM))
    cw, rh, tt = w / 3, h / 3, 4.0  # cell size (mm); title strip
    side = min(cw - 2, rh - tt - 1)
    s_tile = (TILE_UM / span * side * 72 / 25.4) ** 2  # marker area (pt^2) of one 67-um tile at this scale
    for short, (t, c, box, nf) in data.items():
        r, k = grid[short]
        ax = fig.add_axes([(k * cw + 1) / w, (h - r * rh - tt - side) / h, side / w, side / h])
        cx, cy = (c.x_um.min() + c.x_um.max()) / 2, (c.y_um.min() + c.y_um.max()) / 2
        ax.set_xlim(cx - span / 2, cx + span / 2); ax.set_ylim(cy + span / 2, cy - span / 2)
        ax.scatter(c.x_um, c.y_um, s=.15, color="0.8", lw=0, rasterized=True)
        ax.scatter(t.x_um, t.y_um, s=s_tile, marker="s", c=[MORPH_COL[m] for m in t.leiden], lw=0, rasterized=True)
        for _, bb in box.iterrows():
            ax.add_patch(Rectangle((bb.x0, bb.y0), bb.x1 - bb.x0, bb.y1 - bb.y0, fill=False, lw=.25, ec="k"))
        ax.set_axis_off()
        ax.set_title(f"{short} ({nf} FOVs)", fontsize=7, pad=2, color=ORGAN_COL[short[:3]])
        x0, y0 = cx - span / 2 + span * .03, cy + span / 2 - span * .04
        ax.plot([x0, x0 + 2000], [y0, y0], color="k", lw=1.2, solid_capstyle="butt")
        ax.text(x0 + 1000, y0 - span * .015, "2 mm", ha="center", va="bottom", fontsize=6.5)
        axs[short] = ax
    # r8: zoom-ins (column 3, under the key): window centred on the densest tile patch; box drawn on the source map
    # (solid black 0.75 pt) and as the zoom frame. Slots (x, top, width, height) in mm.
    zt = h - 31
    slots = {"APE-1": (2 * cw + 1, zt, 25.5, 25.5), "ILE-1": (2 * cw + 28.5, zt, 25.5, 25.5),
             "COL-1": (2 * cw + 1, zt - 25.5 - 5.5, 53, 2 * rh - 31 - 25.5 - 5.5 - 4.5)}
    for short, (zx, ztop, zw, zh) in slots.items():
        t, _, box, _ = data[short]; c = full[short]
        ww = ZOOMS[short]; hh = ww * zh / zw
        H2, xe, ye = np.histogram2d(t.x_um, t.y_um, bins=[np.arange(t.x_um.min(), t.x_um.max() + ww / 2, ww / 2),
                                                           np.arange(t.y_um.min(), t.y_um.max() + hh / 2, hh / 2)])
        # window = 2x2 half-window bins: >= 8 distinct morphotypes (capped), then most tiles (r9: fewer empty corners)
        ix, iy = np.digitize(t.x_um, xe) - 1, np.digitize(t.y_um, ye) - 1
        sc = {(i, j): (min(8, len(set(t.leiden[(ix // 1 >= i) & (ix <= i + 1) & (iy >= j) & (iy <= j + 1)]))),
                       H2[i:i + 2, j:j + 2].sum()) for i in range(H2.shape[0]) for j in range(H2.shape[1])}
        i, j = max(sc, key=sc.get)
        mx, my = xe[i] + ww / 2, ye[j] + hh / 2
        x0, x1, y0, y1 = mx - ww / 2, mx + ww / 2, my - hh / 2, my + hh / 2
        axs[short].add_patch(Rectangle((x0, y0), ww, hh, fill=False, lw=.75, ec="k", zorder=5))
        zx_ = fig.add_axes([zx / w, (ztop - 3.5 - zh) / h, zw / w, zh / h])
        zx_.set_xlim(x0, x1); zx_.set_ylim(y1, y0)
        cc = c[(c.x_um > x0) & (c.x_um < x1) & (c.y_um > y0) & (c.y_um < y1)]
        tt_ = t[(t.x_um > x0 - TILE_UM) & (t.x_um < x1 + TILE_UM) & (t.y_um > y0 - TILE_UM) & (t.y_um < y1 + TILE_UM)]
        zx_.scatter(tt_.x_um, tt_.y_um, s=(TILE_UM / ww * zw * 72 / 25.4) ** 2, marker="s",
                    c=[MORPH_COL[m] for m in tt_.leiden], lw=0, alpha=.8, rasterized=True)
        zx_.scatter(cc.x_um, cc.y_um, s=.15, color="0.2", lw=0, alpha=.5, rasterized=True)  # cells on top
        for _, bb in box.iterrows():
            zx_.add_patch(Rectangle((bb.x0, bb.y0), bb.x1 - bb.x0, bb.y1 - bb.y0, fill=False, lw=.4, ec="k"))
        zx_.set_xticks([]); zx_.set_yticks([])
        for sp in zx_.spines.values():
            sp.set_visible(True); sp.set_linewidth(.75); sp.set_color("k")
        zx_.set_title(f"{short}, zoom", fontsize=7, pad=2, color=ORGAN_COL[short[:3]])
        bx, by = x0 + ww * .08, y1 - hh * .06
        zx_.plot([bx, bx + 500], [by, by], color="k", lw=1.2, solid_capstyle="butt")
        zx_.text(bx + 250, by - hh * .025, "500 µm", ha="center", va="bottom", fontsize=6.5,
                 bbox=dict(fc="white", ec="none", pad=.6, alpha=.85))
    # morphotype key, top of column 3 (r8: compact, 3 columns)
    kx = fig.add_axes([(2 * cw + 1) / w, (h - 28) / h, (cw - 1) / w, 27 / h]); kx.set_axis_off()
    hd = [Line2D([], [], marker="s", ls="", ms=5, mfc=MORPH_COL[m], mec="none") for m in range(18)]
    hd += [Rectangle((0, 0), 1, 1, fill=False, lw=.5, ec="k"), Line2D([], [], marker="o", ls="", ms=3, mfc="0.85", mec="none")]
    kx.legend(hd, [f"M{m}" for m in range(18)] + ["FOV", "cell"], ncol=3, loc="upper left",
              fontsize=6.5, handletextpad=.3, columnspacing=1, labelspacing=.3, title="CONCH morphotype (tile)",
              title_fontsize=7, alignment="left")
    p = bf.PAN / "v3_S7_A_tiles_on_fovs.png"
    fig.savefig(p, dpi=600); style.plt.close(fig)
    return p


def s7d_density():
    """preprint 2f lower part (cell density / inter-morphotype distance triangle); moved here from Figure 4G (r7) so the
    term heatmap there could be enlarged. Columns numbered as in the raster (= morphotypes M0-M17)."""
    from fig5_v3 import FIG2 as F2
    g = bf.PAN / "v3_F5_G_terms.png"  # written by fig5_v3.spec() (same build); crop px y 1925-2838
    if not g.exists():
        cut("v3_F5_G_terms", F2, (.655, .335, 1, .765), blanks=[(.6, .640, .763, .8), (.64, .32, .672, .352)])
    from PIL import Image
    im = Image.open(g).convert("RGB")
    im = im.crop((500, 1925, im.width, im.height))
    # 2026-11-22: the raster's horizontal two-digit column labels ran together ("15121014"); white them out and redraw
    # the same numbers rotated 90° at the same size (Arial, 45 px em = 32 px cap), centred on the 17-column grid
    # (heatmap x 74-895 px, pitch 48.3; column 0 = morphotype 9, empty in the top row)
    from PIL import ImageDraw, ImageFont
    ImageDraw.Draw(im).rectangle((0, 0, 910, 62), fill="white")
    # 2026-11-23b: labels now "M9", "M0", ... (as in Figure 4); 50 px of white added on top for the longer labels
    pad = Image.new("RGB", (im.width, im.height + 50), "white"); pad.paste(im, (0, 50)); im = pad
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 45)
    pitch = (895 - 74) / 17
    for i, lab in enumerate(f"M{m}" for m in "9 0 6 7 15 12 10 14 4 16 2 1 3 17 11 8 5 13".split()):
        b = font.getbbox(lab, anchor="ls")
        t = Image.new("RGB", (b[2] - b[0] + 2, b[3] - b[1] + 2), "white")
        ImageDraw.Draw(t).text((1 - b[0], 1 - b[1]), lab, fill="black", font=font, anchor="ls")
        t = t.rotate(90, expand=True)
        cx = 74 - pitch + pitch * (i + 0.5)
        im.paste(t, (int(cx - t.width / 2), 110 - t.height))
    p = bf.PAN / "v3_S7_D_density_distance.png"
    im.save(p)
    return p


def s7c_heldout(w, h):
    """Leave-one-slide-out CCA: held-out-slide canonical r per slide (moved from Fig 3G, round 6 audit)."""
    import numpy as np
    from scipy.stats import wilcoxon, false_discovery_control
    from fig3_v3 import ptxt
    lo = pd.read_csv(G / "cca_loso_primary.csv", index_col=0)
    fig, b = panel_fig(w, h)
    fig.subplots_adjust(left=.22, right=.97, top=.8, bottom=.22)
    x = np.arange(3)
    rng = np.random.default_rng(0)
    for og in ["APE", "ILE", "COL"]:
        s_ = lo[lo.index.str.contains(f"_{og}_")]
        for k, c_ in enumerate(lo.columns):
            b.scatter(np.full(len(s_), k) + rng.uniform(-.15, .15, len(s_)), s_[c_], s=9, color=ORGAN_COL[og], lw=0,
                      label=og if k == 0 else None)
    b.hlines(lo.median(), x - .3, x + .3, color="k", lw=1)
    b.axhline(0, color="0.6", lw=.5)
    b.set_ylabel("held-out canonical r"); b.set_ylim(-.4, 1.05); b.set_yticks([0, .5, 1])
    pv = [wilcoxon(lo[c_]).pvalue for c_ in lo.columns]
    qv = false_discovery_control(pv)
    for c_, p_, q_ in zip(lo.columns, pv, qv):
        print(f"  S7C held-out {c_}: one-sample Wilcoxon vs 0, n = {len(lo)} slides, median r = {lo[c_].median():.3f}, "
              f"r > 0 in {(lo[c_] > 0).sum()}/{len(lo)}, P = {p_:.3g}, BH q = {q_:.3g}")
    for k, q_ in enumerate(qv):
        b.text(k, 1.05, ptxt(q_), ha="center", va="bottom", fontsize=6.5)
    b.set_xticks(x, ["CC1", "CC2", "CC3"]); b.set_xlim(-.5, 2.5)
    b.legend(loc="upper center", bbox_to_anchor=(.5, -.12), fontsize=6.5, handletextpad=0, ncol=3, columnspacing=.6)
    b.set_title("Held-out slides: APE, ILE\ntransfer; COL weaker", fontsize=7, pad=10)
    p = bf.PAN / "v3_S7_C_cca_heldout.png"
    fig.savefig(p, dpi=600); style.plt.close(fig)
    return p


def s7b_cca(w, h):
    """In-sample CCA (CC1-3, all 7 slides pooled) vs within-slide FOV-shuffle null (1,000x); moved from Fig 3F (round 6)."""
    import json
    import numpy as np
    null = pd.read_csv(G / "cca_perm_null_primary.csv")
    rs = json.load(open(G / "results_summary.json"))[0]
    obs, pv = rs["cca_insample"][:3], rs["cca_perm_p"]
    fig, a = panel_fig(w, h)
    fig.subplots_adjust(left=.22, right=.97, top=.8, bottom=.22)
    x = np.arange(3)
    vp = a.violinplot([null[c] for c in null.columns], x, widths=.7, showextrema=False)
    for body in vp["bodies"]:
        body.set_facecolor(style.NULL); body.set_alpha(.6); body.set_edgecolor("none")
    a.scatter(x, obs, marker="D", s=12, color=style.ACCENT, zorder=3, label="observed")
    a.scatter([], [], marker="s", s=12, color=style.NULL, alpha=.6, label="FOV shuffle")
    for k, p_ in enumerate(pv):
        a.text(k, 1.0, f"P = {p_:.3f}", ha="center", va="bottom", fontsize=6.5)
    print(f"  S7B in-sample CCA {obs} vs within-slide FOV shuffle (1,000x), empirical P = {pv}")
    a.set_ylabel("in-sample canonical r"); a.set_ylim(0, 1.0)
    a.set_xticks(x, ["CC1", "CC2", "CC3"])
    a.legend(loc="lower left", fontsize=6.5, handletextpad=.2, borderaxespad=.1)
    a.set_title("All slides pooled: every CC\nexceeds the shuffle", fontsize=7, pad=10)
    p = bf.PAN / "v3_S7_C_cca_null.png"
    fig.savefig(p, dpi=600); style.plt.close(fig)
    return p


def spec():
    P = bf.P
    # r7: A redrawn from mapped/ parquets (short slide names, morphotype key, scale bars); B-D enlarged; D new
    qc = s7a_tiles(168, 150)
    cca = s7b_cca(54, 62)
    ho = s7c_heldout(54, 62)
    dd = s7d_density()
    # r8: the two GC masks (LN, APE) stacked so A/B fill the space freed by dropping old S9F
    a = F6.vstack("v3_S8_A_gc_cells", EXT4, [(.017, 0, .259, .215), (.259, 0, .5, .215)], gap=.006)
    b = cut("v3_S8_B_gc_integration", EXT4, (.5, 0, 1, .215), blanks=[(.5, 0, .52, .032)])
    # 2026-11-23b: A's ~3-pt "GC cells / Non-GC cells" keys and B's ~14-pt titles re-set at 6-7 pt; organ named per map
    aw = 166 * .53 / 2.94
    a = F6.overlay("v3_S8_A_gc_cells_lbl", a, aw, whites=[(.003, .44, .27, .492), (.003, .531, .27, .582)],
                   texts=[(.03, .022, "LN", dict(fontsize=7, weight="bold", va="top")),
                          (.03, .54, "APE", dict(fontsize=7, weight="bold", va="top")),
                          (.03, .58, "●", dict(fontsize=6, va="top")), (.1, .58, "GC-region cells", dict(fontsize=6, va="top")),
                          (.03, .618, "●", dict(fontsize=6, va="top", color="0.7")),
                          (.1, .618, "other cells", dict(fontsize=6, va="top"))])
    b = F6.overlay("v3_S8_B_gc_integration_lbl", b, 166 * 2.41 / 2.94, whites=[(0, 0, 1, .16)],
                   texts=[(.25, .155, "Integrated GC-region cells, by organ", dict(va="bottom", ha="center")),
                          (.75, .155, "Cell types", dict(va="bottom", ha="center"))])
    c = cut("v3_S8_C_bcell_subtypes", EXT4, (0, .228, 1, .487),  # 2026-11-23b: was .478 (TNFRSF13B cut)
            blanks=[(0, .22, .02, .25), (0, .476, .02, .49)])
    d = cut("v3_S8_D_tcell_subtypes", EXT4, (0, .487, 1, .748),  # 2026-11-23b: was .485-.745 (HLA-DPA1 cut)
            blanks=[(0, .48, .02, .51), (0, .742, .02, .75)])
    e = cut("v3_S8_E_myeloid_subtypes", EXT4, (0, .748, 1, 1), blanks=[(0, .74, .02, .77)])
    return {
        "S7": ("CONCH morphotype mapping: quality control and canonical correlation", [
            [P("A", qc, w=1, h=150)],  # v4: shift control (old B) -> Figure 4F
            # round 6 audit: published-vs-recomputed heatmaps and preprint 2g-i crop removed
            [P("B", cca, w=54, h=62), P("C", ho, w=54, h=62),
             P("D", dd, w=54, h=62, note="from Figure 4G (preprint 2f)")],
        ]),
        "S8": ("Lymphoid-follicle detail: GC-region cells and B, T and myeloid subtypes", [
            [P("A", a, w=.53), P("B", b, w=2.41)],
            [P("C", c, w=1)],
            [P("D", d, w=1)],
            [P("E", e, w=1)],
            # r8: UTAG niche maps (old S9F) dropped; same regions as the Figure 4D omics maps (lead)
            # r7: egress panels (old S9F-H: F6.f_egress, f_pc_fraction, f_egress_robust) cut from S9; functions kept in fig6_v3
        ]),
    }

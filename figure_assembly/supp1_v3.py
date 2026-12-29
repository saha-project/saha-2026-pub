"""Figures S1 (data overview detail), S8 (organ cluster markers; old S9A) and S10 (data portal; old S9B), v3 (v6 renumbering).

S1: UpSets of donor-core modality overlap (regenerated at slot size from the same release tables as
A_verify/t13_upset_cores.py), cells per organ (t01_per_organ.csv), PBMC depth WTx vs 1K subset (F_pbmc),
joint UMAP and per-sample broad composition (preprint Ext Fig 1a/b crops; the withdrawn n = 15.9M title
is replaced). S8: preprint Ext Fig 2 (organ cluster markers). S10: portal screenshot (preprint Fig 6c).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

import style as S
import build_figures as bf
import fig1_v3 as F1

Image.MAX_IMAGE_PIXELS = None
EXT1 = bf.NAT / "Ext_Fig1.png"
UMAP_BOX = (0, 78, 1555, 1245)      # Ext Fig 1a (px)
COMP_BOX = (1601, 0, 4945, 1320)    # Ext Fig 1b (px)
W2 = (168 - 2) / 2                  # two equal panels per row


def save(fig, name):
    return F1.save(fig, name)


# ----------------------------------------------------------------- UpSets
def core_sets():
    d, m, core = F1.release_tables()
    he = pd.read_csv(F1.REL / "zenodo/he_status.csv")[["sample_id", "status"]]
    m = m.drop(columns="status").merge(he, on="sample_id")
    al = set(m.loc[m.status == "aligned (cell-level)", "donor_core"])
    sets = {"CosMx RNA": set(m.loc[(m.platform == "cosmx") & (m.assay_type == "rna"), "donor_core"]),
            "CosMx protein": set(core.index[core.protein]), "Xenium RNA": set(core.index[core.xenium])}
    r, p, x = sets.values()
    assert (len(r & p), len(r & x), len(r & p & x)) == (82, 41, 21), "t13 checks 82/41/21"
    return sorted(core.index), sets, set(core.index[core.he]), al


def upset(cores, sets, name, title, h=50):  # r8: 54 -> 50 for a taller G
    names = list(sets)
    memb = pd.DataFrame({n: [c in sets[n] for c in cores] for n in names}, index=cores)
    combos = memb.value_counts().sort_values(ascending=False)
    combos = combos[[any(k) for k in combos.index]]
    fig = plt.figure(figsize=(W2 * S.MM, h * S.MM))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.6, 1], width_ratios=[1, 2.3], hspace=0.06, wspace=0.05,
                          left=0.33, right=0.98, top=0.86, bottom=0.04)
    ab, ad, aset = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 0])
    xs = np.arange(len(combos))
    ab.bar(xs, combos.values, color=S.NEUTRAL, width=0.6)
    for i, v in zip(xs, combos.values):
        ab.text(i, v + 1, str(v), ha="center", va="bottom", fontsize=6)
    ab.set_xticks([]); ab.set_xlim(-0.5, len(xs) - 0.5); ab.set_ylim(0, combos.max() * 1.2)
    ab.set_ylabel("samples")
    ab.set_title(title, fontsize=7, loc="left", x=-0.85)
    for i, k in enumerate(combos.index):
        on = [j for j, b in enumerate(k) if b]
        ad.scatter([i] * len(names), range(len(names)), color="#dddddd", s=12, lw=0)
        ad.scatter([i] * len(on), on, color=S.NEUTRAL, s=12, lw=0, zorder=2)
        if len(on) > 1:
            ad.plot([i, i], [min(on), max(on)], color=S.NEUTRAL, lw=1, zorder=2)
    ad.set_xlim(ab.get_xlim()); ad.set_ylim(len(names) - 0.5, -0.5); ad.set_axis_off()
    aset.barh(range(len(names)), [len(sets[n]) for n in names], color=S.NULL, height=0.6)
    aset.set_ylim(ad.get_ylim()); aset.invert_xaxis()
    aset.set_yticks(range(len(names))); aset.set_yticklabels([f"{n} ({len(sets[n])})" for n in names], fontsize=6.5)
    aset.yaxis.tick_right(); aset.tick_params(axis="y", length=0, pad=2)
    aset.spines[["left", "top", "right"]].set_visible(False)
    aset.set_xticks([]); aset.spines["bottom"].set_visible(False)
    for t in aset.get_yticklabels():  # labels sit left of the set-size bars
        t.set_horizontalalignment("right"); t.set_x(-0.02)
    aset.yaxis.tick_left(); aset.tick_params(axis="y", length=0)
    return save(fig, name)


def s1_upsets():
    cores, base, he_any, he_al = core_sets()
    # r7b: same 115 cores, two H&E rules; the titles say which (designer read A and B as duplicates)
    a = upset(cores, {**base, "H&E (any)": he_any}, "S1_upset_he_any",
              f"H&E counted if present at all ({len(he_any)} of {len(cores)} samples)")
    b = upset(cores, {**base, "H&E aligned": he_al}, "S1_upset_he_aligned",
              f"H&E counted only if aligned to cells ({len(he_al)} of {len(cores)})")
    return a, b


# ----------------------------------------------------------------- cells per organ
def s1_cells(h=54):
    t = pd.read_csv(bf.AN / "A_verify/t01_per_organ.csv")
    tot = t[t.organ == "total"].iloc[0]
    t = t[t.organ != "total"].assign(abbr=lambda x: x.organ.map(F1.ABBR))
    t = t.set_index("abbr").loc[[o for o in S.ORGANS if o in set(t.organ.map(F1.ABBR))]]
    fig, ax = S.panel_fig(W2, h)
    fig.subplots_adjust(left=0.2, right=0.97, top=0.88, bottom=0.17)
    y = np.arange(len(t))
    ax.barh(y, t.cells_object / 1e6, color=[S.ORGAN_COL[o] for o in t.index], height=0.7)
    for yy, (c, a) in enumerate(zip(t.cells_object, t.acquisitions)):
        ax.text(c / 1e6 + 0.05, yy, f"{c / 1e6:.2f} M ({a} acq.)", va="center", fontsize=6)
    ax.set_yticks(y); ax.set_yticklabels([S.ORGAN_NAME[o] for o in t.index])
    ax.invert_yaxis(); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, t.cells_object.max() / 1e6 * 1.45)
    ax.set_xlabel("cells in release (millions)")
    ax.set_title(f"Ten-organ atlas: {tot.cells_object / 1e6:.1f} M cells, {tot.acquisitions} acquisitions",
                 fontsize=7, loc="left", x=-0.25)
    return save(fig, "S1_cells_per_organ")


# ----------------------------------------------------------------- PBMC depth
def s1_pbmc(h=54):
    ref, qc, _ = F1.pbmc_ref()
    s = ref.spot.values
    fig, ax = S.panel_fig(W2, h)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.8, bottom=0.2)
    x = np.arange(len(s))
    ax.bar(x - .2, qc.loc[s, "median_nCount_RNA"], .4, color=S.METHOD_COL["WTx re-seed"], label="WTx (18,935 genes)")
    ax.bar(x + .2, qc.loc[s, "median_nCount_1K"], .4, color=S.METHOD_COL["1K subset"], label="1K gene subset")
    ax.set_xticks(x); ax.set_xticklabels(ref.lab, rotation=90, fontsize=6); ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(s) - 0.4)
    ax.set_ylabel("median transcripts per cell")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=6.5, borderaxespad=0.2, handlelength=1)
    ax.set_title("PBMC STAMP, CosMx WTx", fontsize=7, loc="left", pad=11)
    return save(fig, "S1_pbmc_depth")


# ----------------------------------------------------------------- preprint Ext Fig 1 crops
def s1_umap(w):
    im = np.asarray(Image.open(EXT1).convert("RGB").crop(UMAP_BOX))
    H, W = im.shape[:2]
    fig, ax = S.panel_fig(w, w * H / W)
    ax.set_position([0, 0, 1, 1]); ax.imshow(im, extent=(0, W, H, 0)); ax.set_axis_off()
    ax.add_patch(Rectangle((115, 85), 720, 110, color="white", lw=0))   # withdrawn "Organ (n=15.9M)"
    ax.add_patch(Rectangle((0, 0), 110, 40, color="white", lw=0))       # old panel letter
    ax.text(140, 140, "Organ (2.87 M CosMx 1K cells)", fontsize=7, weight="bold", va="center")
    return save(fig, "S1_joint_umap")


UMAP_SRC = bf.ROOT / "2025_SAHA/Analysis/_github_release_prep/staging/source_data/Fig1_d_umap_coordinates_RNA.parquet"
BROAD_LAB = {"Epithelial": "epithelial", "Stem": "stem", "Mesenchymal-Stromal": "stromal", "Endothelial": "endothelial",
             "Neuronal-Glial": "neuronal / glial", "Lymphoid-B": "B", "Lymphoid-Plasma": "plasma", "Lymphoid-T": "T",
             "Lymphoid-DC": "DC", "Lymphoid-Other": "other lymphoid", "Myeloid": "myeloid", "Immune-Other": "other immune",
             "Erythroid": "erythroid", "Mixed": "mixed"}


def s1_composition(w, h):
    """F (r7b): broad cell-type composition per CosMx 1K acquisition, redrawn from the published joint-UMAP table
    (same 2.87 M cells as E). Replaces the preprint Ext 1b crop, whose ~170 per-sample bars printed too thin."""
    d = pd.read_parquet(UMAP_SRC, columns=["SAHA_organcode", "SAHA_name", "Insitutype_Broad"])
    t = pd.crosstab(d.SAHA_name, d.Insitutype_Broad.astype(str), normalize="index") * 100
    org = d.groupby("SAHA_name", observed=True).SAHA_organcode.first().astype(str)
    order = sorted(t.index, key=lambda n: (S.ORGANS.index(org[n]), n))
    t = t.loc[order, [c for c in BROAD_LAB if c in t.columns]]
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))
    ax = fig.add_axes([9 / w, 10 / h, (w - 9 - 27) / w, (h - 14.5) / h])
    gap = 0.6
    grp = np.cumsum([0] + [org[a] != org[b] for a, b in zip(order[1:], order[:-1])])
    x = np.arange(len(order)) + gap * grp
    bot = np.zeros(len(order))
    for c in t.columns:
        ax.bar(x, t[c].values, bottom=bot, width=0.85, color=S.LINEAGE_COL[c], lw=0)
        bot += t[c].values
    ax.set_xlim(x[0] - 0.6, x[-1] + 0.6); ax.set_ylim(0, 100); ax.set_yticks([0, 50, 100])
    ax.set_ylabel("% of cells", labelpad=1)
    o = np.array([org[n] for n in order])
    ax.set_xticks([x[o == g].mean() for g in dict.fromkeys(o)], list(dict.fromkeys(o)), fontsize=6.5, rotation=45,
                  ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0, pad=1.5)
    ax.set_title(f"{len(order)} CosMx 1K acquisitions, {len(d) / 1e6:.2f} M cells", fontsize=7, loc="left", pad=3)
    k = fig.add_axes([(w - 25) / w, 1 / h, 25 / w, (h - 2) / h]); k.set_axis_off()
    n = len(t.columns)
    k.set_xlim(0, 1); k.set_ylim(n, 0)
    for i, c in enumerate(t.columns):
        xx, yy = 0, i
        k.add_patch(Rectangle((xx, yy + 0.2), 0.09, 0.6, color=S.LINEAGE_COL[c], lw=0))
        k.text(xx + 0.14, yy + 0.5, BROAD_LAB[c], fontsize=7, va="center")
    return save(fig, "S1_broad_composition")


def spec():
    ua, ub = s1_upsets()
    w_um = 64
    w_cp = 168 - 2 - w_um
    comp_h = w_um * (UMAP_BOX[3] - UMAP_BOX[1]) / (UMAP_BOX[2] - UMAP_BOX[0])  # F matches E's height
    s1 = [
        [bf.P("A", ua, w=1), bf.P("B", ub, w=1)],
        [bf.P("C", s1_cells(), w=1), bf.P("D", s1_pbmc(), w=1)],
        [bf.P("E", s1_umap(w_um), w=w_um), bf.P("F", s1_composition(w_cp, comp_h), w=w_cp)],
        [bf.P("G", F1.f1f(), w=168, h=F1.H_F, note="r7: was Figure 1F")],
    ]
    return {"S1": ("Ten-organ atlas overview: 102 of 115 samples carry two or more molecular modalities", s1),
            "S3": ("Organ-level clusters in colon, appendix and ileum are defined by canonical markers", s8()),
            "S11": ("All release data can be browsed and downloaded through the data portal", s10())}


# ----------------------------------------------------------------- S8 (organ markers) and S10 (portal); v6 split of old S9
LETTERS = [(.021, 0, .045, .03), (.235, 0, .26, .03), (.5, 0, .525, .03),              # a b c (source fractions)
           (.021, .335, .045, .365), (.215, .335, .24, .367), (.5, .335, .525, .365),  # d e f
           (.021, .652, .045, .678), (.226, .648, .24, .668), (.5, .648, .525, .672)]  # g h i
# per column (top, bottom) of each organ row, from blank bands on the letter-blanked image; left-column rows overlap by a
# few px (appendix legend starts above the colon H&E frame ends), so EXTRA whites the neighbour's sliver per crop
ROWS = [[(0, .3378), (.3359, .667), (.667, 1)], [(0, .336), (.336, .636), (.636, 1)]]
EXTRA = {(0, 0): [(0, .3314, .021, .3378), (.021, .3359, .22, .3378)],        # appendix strip + legend top
         (1, 0): [(.22, .3359, .503, .3378), (0, .6628, .021, .667)],      # colon H&E frame, ileum strip
         (2, 0): [(.22, .64, .25, .675)],                                    # r7b: "h" remnant
         (2, 1): [(.4945, .636, .51, .675)]}                                  # r7b: "h"/"i" remnant at the ileum split
WTS = [.4, .6]  # dot plots get more width (gene labels); rows are then set by the dot-plot height


def organ_markers_png():
    import fitz
    p = bf.PAN / "v3_S9_organ_markers.png"
    if not p.exists():
        pg = fitz.open(bf.NAT / "Ext_Fig2.pdf")[0]
        pix = pg.get_pixmap(dpi=600)
        im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        a = np.asarray(im.convert("L")) < 245
        ys, xs = np.where(a)
        im.crop((max(xs.min() - 20, 0), max(ys.min() - 20, 0), xs.max() + 20, ys.max() + 20)).save(p)
    return p


# r7b: per-organ UMAP frames (source px): the crops' "umap 1" (y) / "umap 2" (x) titles are swapped against the usual
# convention and cannot be checked against the per-organ objects (later re-clustering, different layout), so both titles
# are whited out and one neutral "UMAP" label is written under each frame.
UMAP_TITLES = [((570, 1155, 731, 1204), (212, 700, 263, 848), (268, 1029, 1146)),     # colon: x title, y title, frame
               ((556, 2465, 717, 2514), (198, 2010, 249, 2158), (254, 1015, 2457)),   # appendix
               ((548, 3688, 753, 3742), (189, 3238, 241, 3386), (248, 1008, 3684))]   # ileum
SPLIT = {"colon": .503, "appendix": .503, "ileum": .4945}  # ileum: dot-plot labels start left of .503 ("Mixed_Lymphoids")


def organ_markers_fixed():
    from PIL import ImageDraw, ImageFont
    src = organ_markers_png()
    p = bf.PAN / "v3_S8_organ_markers_fixed.png"
    if p.exists() and p.stat().st_mtime > max(src.stat().st_mtime, Path(__file__).stat().st_mtime):
        return p
    im = Image.open(src).convert("RGB")
    dr = ImageDraw.Draw(im)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 46)  # size of the titles it replaces (band to the next row is ~55 px)
    for xt, yt, (fx0, fx1, fy1) in UMAP_TITLES:
        dr.rectangle(xt, fill="white"); dr.rectangle(yt, fill="white")
        dr.text(((fx0 + fx1) / 2, fy1 + 8), "UMAP", fill="black", font=font, anchor="mt")
    relabel(im, dr)
    im.save(p)
    return p


# 2026-11-22: cluster names harmonized with Figure 5 (source clusters Mixed_Immune = colon only, Mixed_Lymphoids =
# ileum + appendix; distinct per-organ clusters). "Lymphoid-structure B cells" does not fit the legend columns, so S3
# prints "LS B cells" (legend defines it). Boxes are source px around the old word; dots = right-aligned bold italic.
RELABEL = [((2555, 545, 2886, 600), "Mixed Immune", "dots"), ((720, 200, 1200, 262), "Mixed Immune", "leg"),
           ((2515, 1960, 2886, 2015), "Mixed Lymphoids", "dots"), ((2640, 2140, 2886, 2195), "LS B cells", "dots"),
           ((315, 1500, 700, 1558), "Mixed Lymphoids", "leg"), ((315, 1300, 560, 1358), "LS B cells", "leg"),
           ((2455, 3005, 2734, 3052), "Mixed Lymphoids", "dots"), ((2575, 2660, 2734, 2708), "LS B cells", "dots"),
           ((588, 2550, 960, 2608), "Mixed Lymphoids", "leg"), ((588, 2735, 800, 2798), "LS B cells", "leg")]


def relabel(im, dr):
    from PIL import ImageFont
    F = {"dots": "/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf", "leg": "/System/Library/Fonts/Supplemental/Arial.ttf"}
    OLD = {"Mixed Immune": "Mixed_Immune", "Mixed Lymphoids": "Mixed_Lymphoids", "LS B cells": "LS_Bcells"}
    a = np.asarray(im).astype(int)
    for (x0, y0, x1, y1), new, kind in RELABEL:
        ink = (a[:, x0:x1].max(2) < 120) & (a[:, x0:x1].max(2) - a[:, x0:x1].min(2) < 40)  # black text only
        on = ink.sum(1) > 0
        top = bot = (y0 + y1) // 2  # text line through the box centre; boxes only locate it
        while on[top - 1]:
            top -= 1
        while on[bot + 1] or on[bot + 2] or on[bot + 3]:  # bridges the gap to a detached underscore
            bot += 1
        xs = np.where(ink[top:bot + 1].any(0))[0]
        bx0, bx1 = x0 + xs.min(), x0 + xs.max()
        size = 10  # font size whose rendering of the old word matches its ink width
        while ImageFont.truetype(F[kind], size + 1).getlength(OLD[new]) <= bx1 - bx0:
            size += 1
        f = ImageFont.truetype(F[kind], size)
        dr.rectangle((bx0 - 2, top - 2, bx1 + 2, bot + 2), fill="white")
        cap = f.getbbox("M", anchor="ls")[1]  # cap top relative to baseline
        dr.text((bx1 if kind == "dots" else bx0, top - cap), new, fill="black", font=f,
                anchor="rs" if kind == "dots" else "ls")


# 2026-11-23b: the ~4-pt cluster keys inside A, C, E are whited out and redrawn at 6.5 pt in a key row below the
# panels (the page had ~35% blank). Names in key order (column-major), as printed in the source keys.
S3_KEYS = {"colon": ["top_crypts", "bottom_crypts", "IgG_plasma", "IgA_plasma", "Mast", "SmoothMuscle", "Low_quality",
                     "Myeloids", "Endothelial", "Mixed Immune", "Fibroblasts"],
           "appendix": ["bottom_crypts", "LS B cells", "Bcell", "Naive_T", "Low_quality", "Mixed Lymphoids", "IgA_plasma",
                        "IgG_plasma", "top_crypts", "EpiTcell_mixed", "Exhausted_CD4", "Myeloids", "Fibroblasts",
                        "Cytotoxic_CD8", "Endothelial", "SmoothMuscle"],
           "ileum": ["top_crypts", "IgA_plasma", "EpiTcell_mixed", "IgG_plasma", "Fibroblasts", "bottom_crypts", "Low_quality",
                     "Mixed Lymphoids", "Lymphatic_Endo", "Endothelial", "Cytotoxic_CD8", "LS B cells", "SmoothMuscle",
                     "Paneth_Stem", "Bcell", "Glial", "CD4", "Myeloids", "Mast"]}


def s3_strip_key(path):
    """White out the source key above the UMAP frame; return [(name, colour)] sampled from the key dots."""
    from scipy import ndimage
    organ = path.stem.split("_")[3]
    a = np.asarray(Image.open(path).convert("RGB")).copy()
    ai = a.astype(int)
    top = np.where((ai.max(2) < 60)[:, 270:1000].sum(1) > 500)[0].min()       # UMAP frame top line
    he = 1100 + np.where((ai.max(2) < 60)[:, 1100:].sum(0) > 300)[0].min()  # H&E frame left line (UMAP frame ends ~1010)
    reg = ai[:top - 5, 110:1050]
    mx, mn = reg.max(2), reg.min(2)
    lab, _ = ndimage.label((mx - mn > 20) | ((mx < 200) & (mx > 140) & (mx - mn < 15)))
    dots = []
    for i, sl in enumerate(ndimage.find_objects(lab)):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if 22 <= h <= 40 and 22 <= w <= 40 and (lab[sl] == i + 1).sum() > 300:
            cy, cx = (sl[0].start + sl[0].stop) // 2, (sl[1].start + sl[1].stop) // 2 + 110
            c = np.median(ai[cy - 4:cy + 5, cx - 4:cx + 5].reshape(-1, 3), 0).astype(int)
            dots.append((cx // 150, cy, "#%02x%02x%02x" % tuple(c)))
    dots.sort()
    names = S3_KEYS[organ]
    assert len(dots) == len(names), (organ, len(dots))
    a[:top - 5, 110:min(he - 4, 1180)] = 255  # stops short of the rotated slide tags
    Image.fromarray(a).save(path)
    return list(zip(names, [d[2] for d in dots]))


def s3_keys(keys, w, h):
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))
    x = 0
    for (organ, L), kk in keys.items():
        ncol = 2
        hd = [Line2D([], [], ls="", marker="o", ms=4.5, mfc=c, mec="none", label=n.replace("_", " ")) for n, c in kk]
        fig.legend(handles=hd, loc="upper left", bbox_to_anchor=(x, 1), ncol=ncol, fontsize=6.5, title=f"{L}, {organ} clusters",
                   title_fontsize=7, alignment="left", handletextpad=.2, labelspacing=.3, columnspacing=.6, borderaxespad=0)
        x += .31 if organ == "colon" else .36
    return save(fig, "S3_cluster_keys")


def s8():
    """preprint Ext 2 split into 3 organ rows x (UMAP + H&E/cluster map, marker dot plot); old a-i letters blanked."""
    from fig5_v3 import cut
    src, rows, keys = organ_markers_fixed(), [], {}
    names = ["colon", "appendix", "ileum"]
    for r, organ in enumerate(names):
        row = []
        cols = [0, SPLIT[organ], 1]
        for c, kind in enumerate(["umap_he", "dots"]):
            L = "ABCDEF"[2 * r + c]
            im = cut(f"v3_S8_{L}_{organ}_{kind}", src, (cols[c], ROWS[c][r][0], cols[c + 1], ROWS[c][r][1]),
                     blanks=LETTERS + EXTRA.get((r, c), []))
            if kind == "umap_he":
                keys[(organ, L)] = s3_strip_key(im)
            row.append(bf.P(L, im, w=WTS[c], note="preprint Ext 2" if L == "A" else ""))
        rows.append(row)
    rows.append([bf.P("", s3_keys(keys, 168, 34), w=1, h=34)])
    return rows


def s10_contents(w, h):
    """Release contents: acquisitions (SpatialData files) and cells per organ x state x assay (release_breakdown.csv)."""
    r = pd.read_csv(F1.REL / "zenodo/release_breakdown.csv")
    r["assay"] = r.platform.map({"cosmx": "CosMx", "xenium": "Xenium"}) + " " + r.assay_type.map({"rna": "RNA", "protein": "protein"})
    r["state"] = r.condition.map({"normal": "healthy", "cancer": "cancer", "disease": "IBD"})
    r["abbr"] = r.organ.map(F1.ABBR)
    cols = ["CosMx RNA", "CosMx protein", "Xenium RNA"]
    g = r.groupby(["abbr", "state", "assay"]).agg(n=("sample_id", "size"), cells=("n_cells", "sum"))
    rows = [(o, s) for o in S.ORGANS for s in ["healthy", "cancer", "IBD"] if (o, s) in g.droplevel(2).index]
    n = np.array([[g.n.get((o, s, c), 0) for c in cols] for o, s in rows])
    cl = np.array([[g.cells.get((o, s, c), 0) for c in cols] for o, s in rows])
    assert n.sum() == 126 and cl.sum() == r.n_cells.sum()
    fig, ax = S.panel_fig(w, h)
    fig.subplots_adjust(left=.16, right=.98, top=.88, bottom=.02)
    # r7b: light tints only (log10 cells mapped onto the pale half of Blues) so every cell carries dark text
    ax.imshow(np.ma.masked_equal(np.log10(cl + 1), 0), cmap="Blues", vmin=3, vmax=9.5, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols)):
            if n[i, j]:
                ax.text(j, i, f"{n[i, j]} · {cl[i, j] / 1e6:.2f} M", ha="center", va="center", fontsize=7, color="k")
    ax.set_xticks(range(len(cols)), cols); ax.xaxis.tick_top(); ax.tick_params(length=0)
    ax.set_yticks(range(len(rows)), [f"{S.ORGAN_NAME[o]}, {s}" for o, s in rows])
    ax.spines[:].set_visible(False)
    ax.set_title(f"Release v1: {n.sum()} acquisitions, {cl.sum() / 1e6:.2f} M cells (acquisitions · cells)",
                 fontsize=7, loc="left", x=-.17, pad=14)
    return save(fig, "S10_release_contents")


def s10_portal():
    """A (r7b): preprint 6c crop with the red (237, 28, 36) frames and arrows recoloured light gray. Only pixels on the
    red-to-white blend are touched (|g - b| < 25), so the magenta / orange cell dots inside the screenshot keep their colour."""
    im = np.asarray(Image.open(bf.NAT / "Fig6.png").convert("RGB")).astype(float)
    H = im.shape[0]
    im = im[int(.437 * H):3090].copy()  # r9: to just below the bottom frame line (row 3082-3084 of 3300); .93 cut it
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    hit = (r > 200) & (g < 235) & (np.abs(g - b) < 25) & (r - g > 20)
    a = np.clip((255 - g) / (255 - 28), 0, 1)[hit]                 # 1 = full red stroke, 0 = white
    im[hit] = (255 - a * (255 - 175))[:, None]                      # -> gray #afafaf at full stroke
    p = bf.PAN / "v3_S10_portal.png"
    Image.fromarray(im.astype(np.uint8)).save(p)
    return p


def s10():
    # r8: old B (acquisitions x cells per organ / state / assay) moved into Table S1 as columns (lead); A alone, full width.
    # Table: analysis/A_verify/s10b_release_contents/. s10_contents() kept for reuse.
    # 2026-11-23b: split into A (home page), B (data-access page) and C (opened sample) so the two small screenshots
    # print ~1.5x larger; the downloads call-out with third-party (Python, R) logos is dropped (formats are in the legend).
    src = s10_portal()
    im = Image.open(src)
    parts = {}
    for k, box in {"home": (40, 0, 825, 330), "access": (960, 0, 1500, 330), "sample": (0, 340, im.width, im.height)}.items():
        q = bf.PAN / f"v3_S11_{k}.png"
        im.crop(box).save(q); parts[k] = q
    return [[bf.P("A", parts["home"], w=66), bf.P("B", parts["access"], w=100)],
            [bf.P("C", parts["sample"], w=1, h=200)]]

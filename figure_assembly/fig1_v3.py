"""Figure 1 (v3): SAHA overview. Revives the preprint Fig 1 layout with release-v1 numbers.

Panels are drawn at their final slot size (style.panel_fig) and saved to panels/v3_F1_*.png.
Sources (read-only): preprint Fig1.png (art for A, C, D), release tables in saha-data-access
(open tier only: data/donors.parquet, zenodo/measurements.csv, zenodo/he_status.csv),
A_verify/t01_per_organ.csv, PROS explorer DZI tiles, E_pros_depth summary table,
F_pbmc tables. Xenium / CosMx cell tables for E were copied from Cayuga
(E_pros_depth/out/a2/A2_{xenium,cosmx}_cells*.parquet) into panels/v3_src/.
F cell map: panels/v3_src/pbmc_spot_cells.csv.gz = one PBMC STAMP sample (C_4) exported on Cayuga by
cell_resource_2026/F_pbmc/50_spot_map.py (centroids + HieraType calls; atlas labels where sampled).
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch
from PIL import Image

import style as S
import build_figures as bf

Image.MAX_IMAGE_PIXELS = None
REL = bf.ROOT / "saha-data-access"
EXP = bf.ROOT / "SAHA/04_Results/CosMx_PROS_A2A3_explorer/A2"
SRC = bf.PAN / "v3_src"
FIG1 = bf.NAT / "Fig1.png"
DPI = 450  # assembler embeds at <= 400 dpi

# slot widths (mm) on the 168 mm usable width. r9 rows (v1 order, lead): A | B (donor strip) ; C (section) | D ; E.
# A stays at its v1 size; the section (C) is turned upright so its column matches the tall depth tier (D).
W_A, W_B = 112, 54                   # row 1: A, B (donor strip, drawn at A's height)
W_L, W_E, W_FULL = 44, 122, 168      # row 2: C (upright section, 44 x 85.6 mm), D (depth tier, 84.9 mm); full width
A_BOX = (60, 55, 1510, 400)          # preprint 1a crop (px at 300 dpi)
C_BOX = (20, 430, 1480, 1180)        # preprint 1c crop (px at 300 dpi)
H_TOP = W_A * (A_BOX[3] - A_BOX[1]) / (A_BOX[2] - A_BOX[0])
AI = bf.ROOT / "2025_SAHA/Publication/Revision_Figures/Fig1.ai"   # vector source of preprint Fig1.png (same art)

ABBR = {v.replace(" ", "_"): k for k, v in S.ORGAN_NAME.items()}
COND = {"normal": "Healthy", "disease": "IBD", "cancer": "Cancer"}
COND_COL = {"Healthy": S.STATE_COL["Healthy"], "IBD": S.STATE_COL["IBD"], "Cancer": "#141414"}  # cancer: not in style


def save(fig, name):
    p = bf.PAN / f"v3_{name}.png"
    fig.savefig(p, dpi=DPI)  # no bbox_inches: keep the exact slot size
    plt.close(fig)
    return p


def text_end(fig, ax, t):
    """x (data units) where text t ends; for laying out inline keys."""
    b = t.get_window_extent(fig.canvas.get_renderer())
    return ax.transData.inverted().transform((b.x1, b.y0))[0]


def mm_axes(w, h):
    """Figure of w x h mm with one axis in mm coordinates, y down."""
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.set_axis_off()
    return fig, ax


def fig1_hi():
    """preprint Fig 1 rendered from the .ai at 600 dpi (2x Fig1.png; same layout, checked: mean |diff| < 11/255)."""
    p = SRC / "Fig1_ai_600.png"
    if not p.exists():
        import fitz
        fitz.open(AI)[0].get_pixmap(dpi=600).save(p)
    return Image.open(p).convert("RGB")


def nature_crop(box):
    """box in Fig1.png (300 dpi) px; returns the 600-dpi pixels of the same region."""
    return np.asarray(fig1_hi().crop(tuple(2 * v for v in box)))


# ----------------------------------------------------------------- release tables (open tier only)
def release_tables():
    d = pd.read_parquet(REL / "data/donors.parquet")
    d = d[d.in_release]
    m = pd.read_csv(REL / "zenodo/measurements.csv")
    he = pd.read_csv(REL / "zenodo/he_status.csv")
    m = m.merge(he[["sample_id", "status"]], on="sample_id", how="left")
    core = pd.DataFrame({
        "rna": m[m.assay_type == "rna"].groupby("donor_core").size() > 0,
        "protein": m[m.assay_type == "protein"].groupby("donor_core").size() > 0,
        "xenium": m[m.platform == "xenium"].groupby("donor_core").size() > 0,
        "he": m[m.status.fillna("no H&E") != "no H&E"].groupby("donor_core").size() > 0,
    }).reindex(d.donor_core).eq(True)
    return d, m, core


def patients():
    d, _, core = release_tables()
    d = d.join(core, on="donor_core")
    d["abbr"] = d.organ.map(ABBR)
    p = d.groupby("donor_id").agg(organs=("abbr", lambda s: sorted(set(s), key=S.ORGANS.index)),
                                  cond=("condition", "first"), protein=("protein", "any"),
                                  xenium=("xenium", "any"), he=("he", "any"))
    p["cond"] = p.cond.map(COND)
    p["o"] = p.organs.map(lambda o: S.ORGANS.index(o[0]))
    p["c"] = p.cond.map(list(COND.values()).index)
    p = p.sort_values(["o", "c", "protein", "xenium", "he"], ascending=[True, True, False, False, False])
    n = p.cond.value_counts()
    want = {"Healthy": 50, "IBD": 20, "Cancer": 16}
    if len(p) != 86 or any(n.get(k, 0) != v for k, v in want.items()):  # report, don't force
        print(f"  ! Fig 1B: release gives {len(p)} patients {n.to_dict()}, text says 86 (50/20/16)")
    return p


# ----------------------------------------------------------------- A: scale strip (preprint art, new numbers)
def f1a():
    im = nature_crop(A_BOX)
    W, H = A_BOX[2] - A_BOX[0], A_BOX[3] - A_BOX[1]    # draw in 300-dpi px coordinates
    fig, ax = S.panel_fig(W_A, H_TOP)
    ax.set_position([0, 0, 1, 1]); ax.imshow(im, extent=(0, W, H, 0), interpolation="lanczos"); ax.set_axis_off()
    boxes = [(5, 280), (292, 570), (582, 860), (870, 1148), (1158, 1440)]
    new = [("102", " donors"), ("10", " organs"), ("135", " acquisitions"), ("17.3 M", " cells"), ("", "RNA·protein·H&E")]
    r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()

    def w(t):
        b = t.get_window_extent(r); return inv.transform((b.x1, 0))[0] - inv.transform((b.x0, 0))[0]
    for (x0, x1), (num, lab) in zip(boxes, new):
        fill = im[600, 2 * (x0 + 20)] / 255
        ax.add_patch(Rectangle((x0 + 10, 278), x1 - x0 - 20, 56, color=fill, lw=0, zorder=2))
        t1 = ax.text(0, 0, num, fontsize=7.5, weight="bold", va="center", zorder=3)
        t2 = ax.text(0, 0, lab, fontsize=7, va="center", zorder=3)
        x = (x0 + x1) / 2 - (w(t1) + w(t2)) / 2
        t1.set_position((x, 306)); t2.set_position((x + w(t1), 306))
    ax.add_patch(Rectangle((348, 229), 176, 35, color="white", lw=0, zorder=2))  # old "(5 diseases)"
    ax.text(436, 246, "+ 4 diseases", fontsize=7, weight="bold", ha="center", va="center", zorder=3)
    return save(fig, "F1_A_overview")


# ----------------------------------------------------------------- B: donor strip, drawn on an mm axis (y down)
def f1b_donors(W, H):
    """B: donor strip, one column per donor; rows organ / health status / measured layers. Title counts in the legend."""
    fig, ax = mm_axes(W, H)
    p = patients()
    n = len(p)
    x0, x1 = 17.0, W - 0.3
    cw = (x1 - x0) / n
    rows = [("Organ", None), ("Health status", None), ("CosMx protein", "protein"), ("Xenium", "xenium"), ("H&E", "he")]
    pitch, nkey = 3.1, 4                              # key line pitch; 2 organ lines, 1 state line, 1 footnote
    y, gap = 0.3, 0.4
    rh = (H - y - 1.7 - nkey * pitch - len(rows) * gap) / len(rows)   # strip rows take the rest of the slot
    for k, (lab, col) in enumerate(rows):
        yy = y + k * (rh + gap)
        ax.text(x0 - 0.8, yy + rh / 2, lab, fontsize=7, ha="right", va="center")
        for i, (_, r) in enumerate(p.iterrows()):
            if k == 0:
                # ponytail: primary organ only; 5 ileum donors also gave rectum (legend), split cells read as artefacts
                c = S.ORGAN_COL[r.organs[0]]
            elif k == 1:
                c = COND_COL[r.cond]
            else:
                c = S.NULL if r[col] else "#ececec"
            ax.add_patch(Rectangle((x0 + i * cw, yy), cw, rh, color=c, lw=0))
    cols = [j * W / 5 for j in range(5)]              # keys on a 5-column grid
    ly = y + len(rows) * (rh + gap) + 1.7
    present = [o for o in S.ORGANS if any(o in r for r in p.organs)]
    organ_keys = [(S.ORGAN_COL[o], o + ("*" if o == "REC" else "")) for o in present]
    state_keys = [(COND_COL[c], c.lower() if c != "IBD" else c) for c in ["Healthy", "IBD", "Cancer"]] + [(S.NULL, "measured")]
    for keys in (organ_keys, state_keys):
        for j, (c, t) in enumerate(keys):
            xx, yy = cols[j % 5], ly + pitch * (j // 5)
            ax.add_patch(Rectangle((xx, yy - 0.85), 1.7, 1.7, color=c, lw=0))
            ax.text(xx + 2.3, yy, t, fontsize=7, va="center")
        ly += pitch * ((len(keys) - 1) // 5 + 1)
    if "REC" in present:
        ax.text(0, ly, "* rectum: IBD cohort only", fontsize=7, va="center")
    return save(fig, "F1_B_donors")


C_SEG = (71.25, 658.25, 355.25, 954.5)    # dotted "cell segmentations" inset (preprint 1c px, stroke centre)
C_SEG_SRC = (502.75, 833.75, 570.25, 906.25)   # dotted source box inside the RNA inset
C_STROKE = 8                              # inset frame stroke in the art (px at 300 dpi)
C_LABELS = [("RNA", (420, 960, 540, 1016)), ("Niches", (982, 846, 1144, 894)),
            ("Protein", (1146, 694, 1318, 739)), ("H&E structures", (616, 1086, 974, 1134)),
            ("", (60, 618, 345, 653))]     # last: the italic "cell segmentations" label
C_SCALE = (1349.5, 1459.5, 1167)          # 500 um bar (preprint 1c legend: "scale bar of the H&E background, 500 um")


def f1c_section():
    """C (r9): layered section (preprint 1c) turned 90 deg clockwise to stand in the W_L column beside D.
    Labels and the 500 um bar are whited out of the art and redrawn upright."""
    k = W_L / (C_BOX[3] - C_BOX[1])                       # mm per preprint px (art height -> panel width)
    h = (C_BOX[2] - C_BOX[0]) * k
    fig, ax = mm_axes(W_L, h)
    im = nature_crop(C_BOX).copy()

    def px(x, y):                                          # preprint px -> mm on the rotated panel
        return (C_BOX[3] - y) * k, (x - C_BOX[0]) * k

    def box(b):                                            # source-px box -> (x, y, w, h) mm after rotation
        (xa, ya), (xb, yb) = px(b[0], b[1]), px(b[2], b[3])
        return min(xa, xb), min(ya, yb), abs(xb - xa), abs(yb - ya)

    def white(b, fill=True):                               # remove a source-px box from the 600-dpi crop
        y0, y1, x0, x1 = 2 * (b[1] - C_BOX[1]), 2 * (b[3] - C_BOX[1]), 2 * (b[0] - C_BOX[0]), 2 * (b[2] - C_BOX[0])
        if fill:
            im[y0:y1, x0:x1] = 255
            return
        # r9: the old labels sit on tissue; a white patch would show once the labels move, so inpaint them
        from skimage.restoration import inpaint_biharmonic
        P = 12
        ya, xa = max(y0 - P, 0), max(x0 - P, 0)
        win = im[ya:y1 + P, xa:x1 + P].astype(float) / 255
        from scipy.ndimage import binary_dilation
        mask = np.zeros(win.shape[:2], bool)
        sub = win[y0 - ya:y1 - ya, x0 - xa:x1 - xa]
        mask[y0 - ya:y1 - ya, x0 - xa:x1 - xa] = sub.max(axis=-1) < 0.35          # black label ink only
        mask = binary_dilation(mask, iterations=3)
        im[ya:y1 + P, xa:x1 + P] = (inpaint_biharmonic(win, mask, channel_axis=-1) * 255).clip(0, 255).astype(np.uint8)
    white((C_BOX[0], C_BOX[1], 75, 478))                   # old panel letter "c"
    for _, b in C_LABELS:
        white(b, fill=False)
    white((1345, 1156, 1465, 1176))                        # 500 um bar (redrawn horizontal below)
    ax.imshow(np.rot90(im, k=-1), extent=(0, W_L, h, 0), interpolation="lanczos")
    lw = C_STROKE * k / 0.3528 * 0.95                      # px -> pt, same weight as the solid frames in the art
    for b in (C_SEG, C_SEG_SRC):
        ax.add_patch(Rectangle(box(b)[:2], *box(b)[2:], fill=False, lw=lw, color="k", joinstyle="miter", zorder=3))
    for (sx, sy), (dx, dy) in [((C_SEG_SRC[0], C_SEG_SRC[1]), (C_SEG[2], C_SEG[1])),
                               ((C_SEG_SRC[0], C_SEG_SRC[3]), (C_SEG[2], C_SEG[3]))]:
        (xa, ya), (xb, yb) = px(sx, sy), px(dx, dy)
        ax.plot([xa, xb], [ya, yb], color="0.35", lw=0.4, zorder=3)
    halo = [pe.withStroke(linewidth=1.5, foreground="white")]
    # labels beside their insets on the upright art (mm; read off the render, insets do not move)
    for t, x, y, ha in [("RNA", 12.6, 27.0, "right"), ("H&E structures", 12.4, 56.3, "center"),
                        ("Niches", 19.6, 61.0, "right"), ("Protein", 28.0, 71.0, "right")]:
        ax.text(x, y, t, fontsize=7, weight="bold", ha=ha, va="center", zorder=4, path_effects=halo)
    x, y, w, _ = box(C_SEG)
    ax.text(x + w / 2, y - 0.4, "Segmentation", fontsize=7, weight="bold", ha="center", va="bottom", zorder=4,
            path_effects=halo)
    sb = (C_SCALE[1] - C_SCALE[0]) * k                     # 500 um
    ax.plot([W_L - 0.5 - sb, W_L - 0.5], [h - 0.6] * 2, color="k", lw=1.0, solid_capstyle="butt", zorder=4)
    ax.text(W_L - 0.3, h - 1.1, "500 µm", fontsize=7, ha="right", va="bottom", zorder=4)
    return save(fig, "F1_C_section")


# ----------------------------------------------------------------- D: organ atlas grid
D_IMG = (50, 1550, 2437, 2492)                           # H&E / protein / RNA / UMAP rows of preprint 1e
D_COLS = [158, 411, 664, 918, 1171, 1424, 1677, 1929, 2181, 2435]
D_HEAD, D_FOOT = 9.0, 13.0


def f1d():
    t = pd.read_csv(bf.AN / "A_verify/t01_per_organ.csv")
    t = t[t.organ != "total"].assign(abbr=lambda x: x.organ.map(ABBR)).set_index("abbr")
    v2 = int(pd.read_parquet(REL / "data/v2/samples.parquet").n_cells.sum())  # prostate depth tier (all prostate)
    t.loc["PROS", "cells_object"] += v2
    d, m, core = release_tables()
    c = core.join(d.set_index("donor_core").organ).assign(abbr=lambda x: x.organ.map(ABBR))
    mods = c.groupby("abbr")[["rna", "protein", "xenium", "he"]].any()
    states = d.assign(abbr=d.organ.map(ABBR)).groupby("abbr").condition.agg(lambda s: [COND[v] for v in COND if v in set(s)])
    im = nature_crop(D_IMG)
    k = W_FULL / (D_IMG[2] - D_IMG[0])                   # mm per preprint px (im is the 600-dpi render, 2x)
    hi = (D_IMG[3] - D_IMG[1]) * k
    H = D_HEAD + hi + D_FOOT
    fig, ax = mm_axes(W_FULL, H)
    ax.imshow(im, extent=(0, W_FULL, D_HEAD + hi, D_HEAD), interpolation="lanczos")
    xs = [(c - D_IMG[0]) * k for c in D_COLS]
    for x in xs:
        ax.plot([x, x], [0, H - 3.4], color="k", lw=0.6)
    ax.plot([xs[0], xs[-1]], [0, 0], color="k", lw=1.2); ax.plot([xs[0], xs[-1]], [H - 3.4] * 2, color="k", lw=1.2)
    ax.plot([xs[0], xs[-1]], [D_HEAD, D_HEAD], color="k", lw=0.4)
    mcol = {"rna": S.PLATFORM_COL["CosMx 1K"], "protein": S.PLATFORM_COL["CosMx protein"],
            "xenium": S.PLATFORM_COL["Xenium 377"], "he": S.PLATFORM_COL["H&E"]}
    for o, a, b in zip(S.ORGANS, xs[:-1], xs[1:]):
        cx = (a + b) / 2
        ax.text(cx, 2.4, o, fontsize=7.5, weight="bold", ha="center", va="center", color=S.ORGAN_COL[o])
        ax.text(cx, 5.0, S.ORGAN_NAME[o], fontsize=7, ha="center", va="center")
        st = states[o]
        bw = 8.4
        for j, s in enumerate(st):
            bx = cx - (len(st) * bw + (len(st) - 1) * 0.6) / 2 + j * (bw + 0.6)
            ax.add_patch(FancyBboxPatch((bx, 6.5), bw, 2.0, boxstyle="round,pad=0,rounding_size=0.9",
                                        color=COND_COL[s], lw=0))
            ax.text(bx + bw / 2, 7.5, s, fontsize=6.5, color="white", ha="center", va="center")
        fy = D_HEAD + hi
        ax.text(cx, fy + 2.6, f"{t.loc[o, 'cells_object'] / 1e6:.2f} M cells", fontsize=7, ha="center", va="center")
        for j, key in enumerate(mcol):
            dx = cx + (j - 1.5) * 3.6
            on = mods.loc[o, key]
            ax.scatter([dx], [fy + 6.8], s=26, marker="o", lw=0.8, zorder=3,
                       facecolor=mcol[key] if on else "white", edgecolor=mcol[key])
    ly, xx = H - 1.6, xs[0]
    for lab, key in [("CosMx RNA", "rna"), ("CosMx protein", "protein"), ("Xenium", "xenium"), ("H&E", "he")]:
        ax.scatter([xx + 0.8], [ly], s=22, lw=0.6, facecolor=mcol[key], edgecolor=mcol[key])
        xx = text_end(fig, ax, ax.text(xx + 2.2, ly, lab, fontsize=7, va="center")) + 2.0
    ax.scatter([xx + 0.8], [ly], s=22, lw=0.8, facecolor="white", edgecolor="0.4")
    ax.text(xx + 2.2, ly, "open: none in that organ", fontsize=7, va="center")
    # row arrow of preprint 1e (H&E -> protein -> RNA -> UMAP), cut off by the crop: continue the line, add the head
    lx = (84.5 - D_IMG[0]) * k
    ax.add_patch(FancyArrowPatch((lx, D_HEAD + hi - 1), (lx, D_HEAD + hi + 4.5), arrowstyle="-|>",
                                 mutation_scale=7, lw=1.1, color="k", shrinkA=0, shrinkB=0))
    return save(fig, "F1_D_organs"), H


# ----------------------------------------------------------------- E: depth tier picture
PX_UM = 0.48124
TYPE_GROUP = {"Luminal epithelial": "Epithelial", "Club/hillock epithelial": "Epithelial", "Basal epithelial": "Epithelial",
              "Seminal vesicle/ED epithelium": "Epithelial", "Fibroblast": "Mesenchymal-Stromal",
              "Smooth muscle": "Mesenchymal-Stromal", "Endothelial": "Endothelial", "Myeloid": "Myeloid",
              "Mast cell": "Myeloid", "Plasma cell": "Lymphoid-Plasma", "Unresolved": "Mixed"}
TYPE_LAB = {"Epithelial": "epithelial", "Mesenchymal-Stromal": "stromal", "Endothelial": "endothelial",
            "Myeloid": "myeloid / mast", "Lymphoid-Plasma": "plasma", "Mixed": "unresolved"}


def dzi_region(name, level, box):
    """Stitch DeepZoom tiles (512 px, overlap 1) for a canvas-px box at a given level."""
    f = 2 ** (15 - level)
    x0, y0, x1, y1 = (int(v / f) for v in box)
    d = EXP / f"{name}_files" / str(level)
    out = Image.new("RGB", (x1 - x0, y1 - y0))
    for ty in range(y0 // 512, (y1 - 1) // 512 + 1):
        for tx in range(x0 // 512, (x1 - 1) // 512 + 1):
            p = d / f"{tx}_{ty}.jpg"
            if p.exists():
                out.paste(Image.open(p).convert("RGB"), (tx * 512 - (1 if tx else 0) - x0, ty * 512 - (1 if ty else 0) - y0))
    return np.asarray(out)


def cells_in(df, box):
    x = df.x_um / PX_UM
    y = (df.y_um / 0.12031 + 4255) / 4  # canvas y0 = -4255 raw px, bin 4 (canvas.json)
    keep = (x >= box[0]) & (x < box[2]) & (y >= box[1]) & (y < box[3])
    return x[keep] - box[0], y[keep] - box[1], df.major[keep].map(TYPE_GROUP).fillna("Mixed")


def protein_rgb(level, box):
    ch = {n: dzi_region(f"prt_{n}", level, box)[..., 0] / 255.0 for n in ["PanCK", "CD45", "DNA", "Membrane"]}
    return np.clip(np.dstack([ch["CD45"] * 1.2 + ch["Membrane"] * .25, ch["PanCK"] + ch["Membrane"] * .25,
                              ch["DNA"] * .9 + ch["Membrane"] * .25]), 0, 1) ** 0.6  # gamma for print


D_BOX = (5200, 12960, 7250, 15010)   # canvas px, A2 Core_ID 21; r7b: square (taller D row), inside CosMx/protein FOVs
ZOOM = (6030, 13900, 6330, 14200)    # 144 um square, gland edge (full-resolution tiles)


def f1e():
    """D: depth-tier layers of one prostate sample + full-resolution zooms that show the registration."""
    he = dzi_region("he", 14, D_BOX)
    prt = protein_rgb(14, D_BOX)
    zhe, zprt = dzi_region("he", 15, ZOOM) / 255.0, protein_rgb(15, ZOOM)
    cos = pd.read_parquet(SRC / "A2_cosmx_cells_core.parquet")
    xen = pd.read_parquet(SRC / "A2_xenium_cells.parquet")
    bw, bh = D_BOX[2] - D_BOX[0], D_BOX[3] - D_BOX[1]
    zw = ZOOM[2] - ZOOM[0]
    gy, gx, gz, cap = 5.0, 10.0, 2.6, 6.8  # r7b: every D label 7 pt
    th = (W_E - gx - 2.4) / (2 * bw / bh + 1)  # r7: height follows the slot width (2 tiles + zoom column)
    zs = th
    tw = th * bw / bh
    fig, ax = mm_axes(W_E, 2 * th + gy + cap)
    zx = W_E - zs
    pos = {"he": (0, 0), "rna": (tw + gx, 0), "prt": (tw + gx, th + gy), "xen": (0, th + gy)}
    lab = {"he": "H&E", "rna": "CosMx WTx RNA", "prt": "CosMx protein\n(same section)", "xen": "Xenium 5K\n(serial section)"}

    def tile(key):
        x, y = pos[key]; return (x, x + tw, y + th, y)
    ax.imshow(he, extent=tile("he"), interpolation="lanczos")
    ax.imshow(prt, extent=tile("prt"), interpolation="lanczos")
    for key, df in [("rna", cos), ("xen", xen)]:
        x0, x1, y1, y0 = tile(key)
        ax.add_patch(Rectangle((x0, y0), tw, th, color="black", lw=0))
        cx, cy, g = cells_in(df, D_BOX)
        order = np.argsort(g.values == "Mixed")[::-1]  # unresolved underneath
        ax.scatter(x0 + cx.values[order] / bw * tw, y0 + cy.values[order] / bh * th, s=1.1, lw=0,
                   c=[S.LINEAGE_COL[v] for v in g.values[order]], rasterized=True)
    # zoom 1: H&E with the CosMx RNA cell centroids; zoom 2: H&E / protein checkerboard (4 x 4)
    ax.imshow(zhe, extent=(zx, W_E, th, 0), interpolation="lanczos")
    cx, cy, g = cells_in(cos, ZOOM)
    ax.scatter(zx + cx.values / zw * zs, cy.values / zw * zs, s=3, lw=0.3, edgecolor="white",
               c=[S.LINEAGE_COL[v] for v in g.values], zorder=3)
    n = 4
    yy, xx = np.mgrid[:zw, :zw] * n // zw
    chk = np.where(((yy + xx) % 2 == 0)[..., None], zhe, zprt)
    ax.imshow(chk, extent=(zx, W_E, 2 * th + gy, th + gy), interpolation="lanczos")
    zlab = [("H&E + RNA", 0), ("H&E | protein", th + gy)]
    for t, y in zlab:
        ax.add_patch(Rectangle((zx, y), zs, th, fill=False, lw=0.75, color="k", zorder=4))
        ax.text(zx + 0.7, y + 0.8, t, fontsize=7, weight="bold", va="top", color="white",
                path_effects=[pe.withStroke(linewidth=1.2, foreground="black")])
    # zoom footprint on the RNA and protein tiles + leader lines
    fx0, fy0 = (ZOOM[0] - D_BOX[0]) / bw * tw, (ZOOM[1] - D_BOX[1]) / bh * th
    fs = zw / bw * tw
    for key, (zy0, zy1) in [("rna", (0, th)), ("prt", (th + gy, 2 * th + gy))]:
        x, y = pos[key]
        # inset convention: solid black 0.75 pt box (white halo so it reads on the dark tiles)
        ax.add_patch(Rectangle((x + fx0, y + fy0), fs, fs, fill=False, lw=1.6, color="white", zorder=4))
        ax.add_patch(Rectangle((x + fx0, y + fy0), fs, fs, fill=False, lw=0.75, color="k", zorder=4))
        ax.plot([x + fx0 + fs, zx], [y + fy0, zy0], color="0.55", lw=0.4, zorder=3)
        ax.plot([x + fx0 + fs, zx], [y + fy0 + fs, zy1], color="0.55", lw=0.4, zorder=3)
    for key in pos:
        x, y = pos[key]
        ax.add_patch(Rectangle((x, y), tw, th, fill=False, lw=0.5, color="k"))
        dark = key != "he"
        ax.text(x + 0.7, y + 0.8, lab[key], fontsize=7, weight="bold", va="top", color="white" if dark else "k",
                path_effects=[pe.withStroke(linewidth=1.2, foreground="black" if dark else "white")])
    # scale bars: 200 um on H&E, 50 um on the zoom
    sb = 200 / (bw * PX_UM) * tw
    ax.plot([tw - 1.2 - sb, tw - 1.2], [th - 1.2] * 2, color="k", lw=1.2)
    ax.text(tw - 1.2 - sb / 2, th - 1.8, "200 µm", fontsize=7, ha="center", va="bottom")
    sz = 50 / (zw * PX_UM) * zs
    ax.plot([W_E - 1 - sz, W_E - 1], [th - 1.2] * 2, color="white", lw=1.2, zorder=5)
    ax.text(W_E - 1 - sz / 2, th - 1.8, "50 µm", fontsize=7, ha="center", va="bottom", color="white", zorder=5,
            path_effects=[pe.withStroke(linewidth=1.0, foreground="black")])
    # registration error (median held-out landmark error, A2)
    arr = dict(arrowstyle="<|-|>", mutation_scale=5, lw=0.7, color=S.ACCENT)
    ax.add_patch(FancyArrowPatch((tw + 0.4, th / 2), (tw + gx - 0.4, th / 2), **arr))
    ax.text(tw + gx / 2, th / 2 - 1.0, "0.40 µm", fontsize=7, ha="center", va="bottom", color=S.ACCENT)
    rx = tw + gx + tw / 2
    ax.add_patch(FancyArrowPatch((rx, th + 0.3), (rx, th + gy - 0.3), **arr))
    ax.text(rx + 1.0, th + gy / 2, "0.12 µm", fontsize=7, va="center", color=S.ACCENT)
    ax.add_patch(FancyArrowPatch((tw + gx + 0.3, th + 0.3), (tw - 0.3, th + gy - 0.3),
                                 **{**arr, "color": S.NULL, "linestyle": (0, (2, 1))}))
    ax.text(tw / 2, th + gy / 2, "sample level", fontsize=7, ha="center", va="center", color="0.35")
    # keys: lineage dots; protein channels as colored words
    y = 2 * th + gy + 1.9
    xx = 0
    for g, l in TYPE_LAB.items():
        ax.scatter([xx + 0.6], [y], s=9, color=S.LINEAGE_COL[g], lw=0)
        xx = text_end(fig, ax, ax.text(xx + 1.5, y, l, fontsize=7, va="center")) + 1.0
    xx, y = 0, y + 3.2
    for word, col in [("Protein:", "k"), ("PanCK", "#1a9a1a"), ("CD45", "#d62020"), ("DNA", "#2050e0")]:
        xx = text_end(fig, ax, ax.text(xx, y, word, fontsize=7, va="center", color=col,
                                       weight="normal" if col == "k" else "bold")) + 1.2
    return save(fig, "F1_E_depth_tier"), 2 * th + gy + cap


# ----------------------------------------------------------------- F: PBMC composition strip
PBMC_TYPES = [("tcell", "T", "Lymphoid-T"), ("nk", "NK", "Lymphoid-Other"), ("bcell", "B", "Lymphoid-B"),
              ("monocyte", "monocyte", "Myeloid"), ("neutrophil", "monocyte-like†", "Myeloid"),
              ("DC", "DC", "Lymphoid-DC")]  # whole-run HieraType calls: every cell gets one of these six


def pbmc_ref():
    """Healthy reference spots labelled Dn-k (donor n, draw k); no group or timepoint codes."""
    T = bf.AN / "F_pbmc/tables"
    ref = pd.read_csv(T / "healthy_reference_samples.csv")
    qc = pd.read_csv(T / "cosmx_spot_qc.csv").set_index("spot")
    comp = pd.read_csv(T / "cosmx_reference_composition_granular_pct.csv").set_index("spot")
    order = {"PT1": 1, "PT2": 2, "PT3": 3, "PT-extra1": 4, "PT-extra2": 5, "EC1": 1, "EC2": 2, "EC3": 3}
    ref["dn"] = ref.donor.str.extract(r"(\d+)").astype(int)
    ref["o"] = ref.timepoint.map(order)
    ref = ref.sort_values(["dn", "o"])
    ref["draw"] = ref.groupby("dn").cumcount() + 1
    ref["lab"] = [f"D{a}-{b}" + ("*" if isinstance(q, str) else "") for a, b, q in zip(ref.dn, ref.draw, ref.qc_note)]
    return ref, qc, comp


FULL2ATLAS = {"tcell": "tcell", "nk": "nk", "bcell": "bcell", "monocyte": "monocyte", "neutrophil": "neutrophil",
              "dendritic": "DC"}
H_F = 51.0  # r8: taller so the map and zoom grow (lead); S1 page limit


def f1f():
    """F: PBMC STAMP reference. Composition per sample (bars, grouped by donor) + one sample's cell map, whole and zoomed."""
    ref, qc, _ = pbmc_ref()
    s = ref.spot.values
    # bars and map share one label set: whole-run per-cell HieraType calls (F_pbmc/51_full_composition.py)
    comp = pd.read_csv(bf.AN / "F_pbmc/tables/cosmx_composition_hieratype_fullrun_pct.csv", index_col="STAMP_ID")
    comp = comp.rename(columns={"dendritic": "DC"})
    from matplotlib.colors import to_hex, to_rgb
    col = {c: S.LINEAGE_COL[lin] for c, _, lin in PBMC_TYPES}
    col["neutrophil"] = to_hex(0.45 * np.array(to_rgb(col["neutrophil"])) + 0.55)  # myeloid hue, pale
    fig = plt.figure(figsize=(W_FULL * S.MM, H_F * S.MM))

    def axmm(x, y, w, h):  # mm box, y from top
        return fig.add_axes([x / W_FULL, 1 - (y + h) / H_F, w / W_FULL, h / H_F])
    # bars: one per sample, grouped by donor
    ax = axmm(10, 7.0, 48, H_F - 13.5)
    gap = 0.7
    x = np.arange(len(s)) + gap * (ref.dn.values - 1)
    bot = np.zeros(len(s))
    for c, n, _ in PBMC_TYPES:
        v = comp.loc[s, c].values
        ax.bar(x, v, bottom=bot, width=0.86, color=col[c], lw=0)
        bot += v
    low = ref.qc_note.notna().values
    ax.scatter(x[low], np.full(low.sum(), 105), marker="*", s=26, color="k", lw=0, clip_on=False)
    ax.set_xticks([x[ref.dn.values == d].mean() for d in sorted(ref.dn.unique())])
    ax.set_xticklabels(sorted(ref.dn.unique()))
    ax.tick_params(axis="x", length=0, pad=1.5)
    ax.set_xlim(x[0] - 0.6, x[-1] + 0.6); ax.set_ylim(0, 100); ax.set_yticks([0, 50, 100])
    ax.set_ylabel("% of cells"); ax.set_xlabel("donor (one bar per sample)", labelpad=1.5)
    ax.set_title(f"PBMC STAMP, CosMx WTx: {ref.dn.nunique()} donors, {len(s)} samples, "
                 f"{qc.loc[s, 'n_cells'].sum() / 1e6:.2f} M cells", fontsize=7, loc="left", pad=13)  # 2026-11-22: clears the star row
    # shared cell-type key
    k = axmm(60, 6, 16, 32); k.set_axis_off(); k.set_xlim(0, 1); k.set_ylim(len(PBMC_TYPES), 0)
    for i, (c, n, _) in enumerate(PBMC_TYPES):
        k.add_patch(Rectangle((0, i + 0.2), 0.16, 0.6, color=col[c], lw=0))
        k.text(0.24, i + 0.5, n, fontsize=7, va="center")
    k.text(0, len(PBMC_TYPES) + 0.3, "* lower-quality\n   sample", fontsize=7, va="top")
    # one sample's cell map: whole sample and a 250 um zoom (per-cell HieraType calls)
    d = pd.read_csv(SRC / "pbmc_spot_cells.csv.gz")
    d["t"] = d.granular_full.map(FULL2ATLAS)
    cc = np.array([col[t] for t in d.t])
    x0, x1, y0, y1 = d.x_mm.min(), d.x_mm.max(), d.y_mm.min(), d.y_mm.max()
    mh = H_F - 9.0
    mw = mh * (x1 - x0) / (y1 - y0)
    zw = mh                                   # zoom square, same height as the map
    m = axmm(W_FULL - zw - 0.5 - 4.5 - mw, 4.5, mw, mh)
    m.scatter(d.x_mm, d.y_mm, s=0.3, c=cc, lw=0, rasterized=True)
    m.set_xlim(x0, x1); m.set_ylim(y1, y0); m.set_aspect("equal"); m.set_xticks([]); m.set_yticks([])
    m.set_title(f"1 sample, {len(d):,} cells", fontsize=7, loc="left", pad=2)
    zs = 0.25              # r8: 250 um zoom (943 cells; was 150 um, 348 cells)
    zx, zy = 1.50, 13.50   # mm on slide
    m.add_patch(Rectangle((zx, zy), zs, zs, fill=False, lw=0.75, color="black"))
    m.plot([x1 - 0.1 - 0.5, x1 - 0.1], [y1 + 0.12] * 2, color="black", lw=1.2, clip_on=False)
    m.text(x1 - 0.35, y1 + 0.2, "500 µm", fontsize=7, ha="center", va="top")
    z = axmm(W_FULL - zw - 0.5, 4.5, zw, zw)
    w = d[(d.x_mm.between(zx, zx + zs)) & (d.y_mm.between(zy, zy + zs))]
    um = zw / (zs * 1000) * 72 / 25.4         # pt per um in the zoom
    z.scatter(w.x_mm, w.y_mm, s=(5 * um) ** 2, c=cc[w.index], lw=0.2, edgecolor="white")  # ~5 um dots
    z.set_xlim(zx, zx + zs); z.set_ylim(zy + zs, zy); z.set_aspect("equal"); z.set_xticks([]); z.set_yticks([])
    z.set_title("zoom", fontsize=7, loc="left", pad=2)
    z.plot([zx + zs - 0.006 - 0.05, zx + zs - 0.006], [zy + zs - 0.006] * 2, color="black", lw=1.2, zorder=5)
    z.text(zx + zs - 0.031, zy + zs - 0.009, "50 µm", fontsize=7, ha="center", va="bottom",
           bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"), zorder=4)
    for a in (m, z):
        for sp in a.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.5)
    # leader lines from the zoom box to the zoom axes
    from matplotlib.patches import ConnectionPatch
    for (xa, ya), (xb, yb) in [((zx + zs, zy), (0, 1)), ((zx + zs, zy + zs), (0, 0))]:
        fig.add_artist(ConnectionPatch((xa, ya), (xb, yb), "data", "axes fraction", axesA=m, axesB=z,
                                       color="0.6", lw=0.4))
    return save(fig, "F1_F_pbmc")


# ----------------------------------------------------------------- spec
def spec():
    """r9 (v1 order): A | B (donor strip); C (layered section, preprint 1c, upright) | D (depth tier); E organ grid.
    PBMC STAMP (old F) is Figure S1G (supp1_v3 calls f1f)."""
    a = f1a()
    e, h2 = f1e()
    dpath, dh = f1d()
    rows = [
        [bf.P("A", a, w=W_A), bf.P("B", f1b_donors(W_B, H_TOP), w=W_B)],
        [bf.P("C", f1c_section(), w=W_L, note="preprint 1c"), bf.P("D", e, w=W_E)],
        [bf.P("E", dpath, w=W_FULL, h=dh + 1)],
    ]
    return {1: ("SAHA profiles shared tissue blocks across platforms, panels and modalities", rows)}

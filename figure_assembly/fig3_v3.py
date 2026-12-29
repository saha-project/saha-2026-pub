"""Figure 3 (r7; Figure 2 in v4, Figure 3 in v3): one section, two modalities (RNA <-> protein).
A gating tree, B UMAPs, C RNA vs protein maps, D protein-only vs protein+RNA, E per-organ composition (g_composition),
F kappa vs genes per cell (fig4_v3.f_genes). a_ari / b_recovery (1K vs WTx) are drawn here but placed in Figure 2E-F.

Regenerated panels are drawn at their printed slot size (mm) so fonts are true; widths per row sum to
168 mm - 2 mm x (n - 1), the assembler's usable width, so it places them 1:1.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import build_figures as bf
import style as st

A1 = bf.AN / "E_pros_depth/results/a1"
MF = bf.AN / "H_maxfuse/results"
WTX, K1, RND = (st.METHOD_COL[k] for k in ("WTx re-seed", "1K subset", "random 1K"))  # r7: method, not platform, colours
PANEL_NAME = {"19K_seed1": "WTx re-seed", "UCC1K": "1K panel subset", "rand1k": "random 1K (3 draws)"}
# MaxFuse harmonized lineages -> shared lineage colors
HARM = {"Epithelial": "Epithelial", "Endothelial": "Endothelial", "Stromal": "Mesenchymal-Stromal",
        "T": "Lymphoid-T", "B": "Lymphoid-B", "Myeloid": "Myeloid", "Immune-other": "Immune-Other"}
HARM_LAB = {"Stromal": "stromal", "Immune-other": "immune, other", "T": "T", "B": "B"}
KAPPA_MIN = 0.2  # "fair" or better (Landis & Koch); organs below are drawn lighter, never hidden


def ptxt(p, k="q"):
    """'q = 0.003' / 'q = 2e-09' / 'ns' for a P or q value (two-sided, alpha 0.05)."""
    if p >= .05:
        return "ns"
    if p >= .001:
        return f"{k} = {p:.2g}"
    m, e = f"{p:.0e}".split("e")
    return f"{k} = {m} $\\mathregular{{\\times\\,10^{{{int(e)}}}}}$"  # house format (as supp2_v3): Arial lacks U+207B


def save(fig, name):
    p = bf.PAN / f"{name}.png"
    fig.savefig(p, dpi=400)  # no bbox_inches: keep the exact slot size
    plt.close(fig)
    return p


def a_ari(w=56, h=48, narrow=False):
    """narrow: shorter title/labels for a ~50 mm slot (Figure 2E beside 2F-G)."""
    d = pd.read_csv(A1 / "oracle_type_state_recovery_summary.csv")
    fig, ax = st.panel_fig(w, h, layout="constrained")
    for pan, g in d.groupby("panel"):
        rnd = pan.startswith("rand")
        col, lw = (RND, 0.7) if rnd else ((WTX if pan == "19K_seed1" else K1), 1.3)
        mk = "^" if rnd else ("o" if pan == "19K_seed1" else "s")  # r7b: marker = method (greys alone are hard to tell apart)
        ax.plot(g.resolution, g.ARI_type, "-", marker=mk, color=col, lw=lw, ms=3, mec="k" if rnd else col, mew=.3)
        ax.plot(g.resolution, g.ARI_state, "--", marker=mk, color=col, lw=lw, ms=3, mfc="white", mec=col, mew=.7)
    ax.set_xticks([0.5, 1, 2]); ax.set_xticklabels(["0.5", "1", "2"])
    ax.set_xlabel("Leiden resolution"); ax.set_ylabel("ARI vs reference labels")
    ax.set_title("1K panel recovers WTx-level\nclustering, well above random\n1,000-gene subsets" if narrow else
                 "The 1K panel recovers WTx-level clustering,\nwell above random 1,000-gene subsets", loc="left")
    ax.set_ylim(0, 0.85 if narrow else 0.8); ax.set_yticks([0, .2, .4, .6])
    h = [Line2D([], [], color=c, lw=1.3, marker=m, ms=3, mec="k" if m == "^" else c, mew=.3)
         for c, m in ((WTX, "o"), (K1, "s"), (RND, "^"))] + \
        [Line2D([], [], color="k", ls="-", lw=.8, marker="o", ms=3), Line2D([], [], color="k", ls="--", lw=.8, marker="o", ms=3, mfc="white")]
    labs = (["WTx re-seed", "1K subset", "random 1K (×3)", "types (filled)", "states (open)"] if narrow else
            ["WTx re-seed", "1K panel subset", "random 1K (3 draws)", "cell types (filled)", "cell states (open)"])
    ax.legend(h, labs, loc="upper left", ncol=2, fontsize=5.5 if narrow else 6, handlelength=1.6,
              columnspacing=0.6 if narrow else 0.8, borderaxespad=0)
    return save(fig, "v3_F3_A_ari_resolution")


def b_recovery(w=46, h=48, narrow=False):
    d = pd.read_csv(A1 / "oracle_type_state_recovery_summary.csv")
    d["grp"] = d.panel.where(~d.panel.str.startswith("rand"), "rand1k")
    t = d[d.resolution == 1.0].groupby("grp").types_recovered_f1_ge_0_5.agg(["mean", "min", "max"])
    s = d[d.resolution == 2.0].groupby("grp").states_recovered_f1_ge_0_5.agg(["mean", "min", "max"])
    order = ["19K_seed1", "UCC1K", "rand1k"]
    fig, axs = st.panel_fig(w, h, nrows=2, layout="constrained")  # stacked: types on top, states below
    for ax, tab, n, ttl in [(axs[0], t, 10, "cell types (of 10, res 1)"), (axs[1], s, 23, "cell states (of 23, res 2)")]:
        y = np.arange(3)[::-1]
        for yi, g in zip(y, order):
            c = {"19K_seed1": WTX, "UCC1K": K1, "rand1k": RND}[g]
            ax.barh(yi, tab.loc[g, "mean"], color=c, height=.7)
            lab = f"{tab.loc[g, 'mean']:.0f}" if tab.loc[g, "min"] == tab.loc[g, "max"] else \
                f"{tab.loc[g, 'min']:.0f}–{tab.loc[g, 'max']:.0f}"
            ax.text(tab.loc[g, "mean"] + .5, yi, lab, va="center", fontsize=6.5)
        ax.set_xlim(0, 23 * 1.12); ax.set_title(ttl, fontsize=7, loc="left")
        ax.set_xticks([0, 10, 20])  # r7b: one 0-23 axis for types and states (designer)
        ax.set_yticks(y); ax.set_yticklabels(["WTx re-seed", "1K subset", "random 1K"])
    axs[1].set_xlabel("recovered (F1 ≥ 0.5)")
    rnd = f"{s.loc['rand1k', 'min']:.0f}–{s.loc['rand1k', 'max']:.0f}"
    ttl = (f"1K subset matches WTx for\n{t.loc['UCC1K', 'mean']:.0f} of 10 types but only {s.loc['UCC1K', 'mean']:.0f} of 23\n"
           f"states (random 1K: {t.loc['rand1k', 'mean']:.0f}; {rnd})" if narrow else
           f"1K subset matches WTx for cell types ({t.loc['UCC1K', 'mean']:.0f} of 10)\nand recovers "
           f"{s.loc['UCC1K', 'mean']:.0f} of 23 states (random 1K: {t.loc['rand1k', 'mean']:.0f} and {rnd})")
    fig.suptitle(ttl, x=0.02, ha="left", fontsize=7)
    return save(fig, "v3_F3_B_types_states")


def g_composition(w=73, h=60):
    """3E (r7, editor): all nine organs, ordered by median genes per RNA cell (the 3F x axis); organs with
    r9: all organs in full colour (no fading); every organ labelled with its kappa."""
    import fig4_v3 as F4
    c = pd.read_csv(MF / "M1_confusion_scimap_rows_vs_maxfuse_cols.csv")
    t = F4.kappa_table()
    k = t.k7
    chem = pd.read_excel(bf.OUT.parent / "tables/TableS5.xlsx",
                         sheet_name="Atlas per organ").set_index("organ").RNA_chemistry
    fs = lambda o: "none" if chem[o] == "commercial" else ("full" if chem[o].startswith("TAP") else "left")
    lins = ["Epithelial", "Endothelial", "Stromal", "T", "B", "Myeloid", "Immune-other"]
    orgs = t.nFeature_RNA.sort_values().index.tolist()
    fig, ax = st.panel_fig(w, h, layout="constrained")
    x0, dx, step = 0, .85, 2.0
    xt, xl = [], []
    for o in orgs:
        m = c[c.organ == o].set_index("lin_p")[lins].reindex(lins).fillna(0)
        prot = m.sum(1) / m.values.sum()          # protein (SCIMAP) label of every scored cell
        fused = m.sum(0) / m.values.sum()         # RNA label of its MaxFuse-matched RNA cell
        for d, comp in [(0, prot), (dx, fused)]:
            bot = 0
            for L in lins:
                ax.bar(x0 + d, comp[L], .8, bottom=bot, color=st.LINEAGE_COL[HARM[L]], lw=0)
                bot += comp[L]
        xt += [x0, x0 + dx]; xl += ["P", "R"]
        ax.text(x0 + dx / 2, 1.02, f"{o}\nκ {k[o]:.2f}", ha="center", va="bottom", fontsize=6.5, linespacing=1.05)
        ax.plot([x0 + dx / 2], [1.19], "o", ms=3.2, mfc="0.2", mec="0.2", mew=.6, fillstyle=fs(o), clip_on=False,
                transform=ax.get_xaxis_transform() if False else ax.transData)
        x0 += step
    ax.set_xticks(xt); ax.set_xticklabels(xl, fontsize=6.5)
    ax.tick_params(axis="x", length=0, pad=1)
    ax.set_ylim(0, 1.0); ax.set_yticks([0, .5, 1]); ax.set_ylabel("fraction of protein cells")
    ax.set_xlim(-.6, x0 - step + dx + .6)
    ax.spines["bottom"].set_visible(False)
    ax.annotate("", xy=(1, -.075), xytext=(0, -.075), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", lw=.6, color="0.35", mutation_scale=6))
    ax.text(.5, -.1, "median genes per RNA cell, low → high", transform=ax.transAxes, ha="center", va="top",
            fontsize=6.5, color="0.25")
    ax.set_title("Per-organ lineage composition, protein (P) vs matched RNA (R)",
                 loc="left", pad=32)
    h = [Patch(color=st.LINEAGE_COL[HARM[L]], label=HARM_LAB.get(L, L.lower() if L != "T" else L)) for L in lins]
    from matplotlib.lines import Line2D
    h += [Line2D([], [], marker="o", ls="", ms=3.2, mfc="0.2", mec="0.2", mew=.6, fillstyle=f, label=l)
          for f, l in [("full", "pre-commercial RNA"), ("left", "mixed"), ("none", "commercial")]]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(.5, -.19), ncol=5, fontsize=6.5, handlelength=1,
              handletextpad=.3, columnspacing=.8, borderaxespad=0)
    return save(fig, "v3_F3_G_composition")


NULLC = "#8a8a8a"


# ---- 3A-D: preprint crops rebuilt at slot size (r7 designer): keys and labels redrawn at >= 6.5 pt --------------
def _img(path, crop, masks=()):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(path).convert("RGB")
    W, H = im.size
    for m in masks:  # fractions of the crop
        x0, y0, x1, y1 = crop
        cw, ch = (x1 - x0) * W, (y1 - y0) * H
        im.paste((255, 255, 255), (int(x0 * W + m[0] * cw), int(y0 * H + m[1] * ch),
                                   int(x0 * W + m[2] * cw), int(y0 * H + m[3] * ch)))
    return np.asarray(im.crop((int(crop[0] * W), int(crop[1] * H), int(crop[2] * W), int(crop[3] * H))))


def _sample(a, pts):
    """Legend-dot colours sampled from the source image (pts as fractions of the crop) -> hex."""
    H, W = a.shape[:2]
    out = []
    for x, y in pts:
        X, Y = int(x * W), int(y * H)
        c = np.median(a[Y - 3:Y + 4, X - 3:X + 4].reshape(-1, 3), 0).astype(int)
        out.append("#%02x%02x%02x" % tuple(c))
    return out


def _show(fig, rect, a):
    ax = fig.add_axes(rect)
    ax.imshow(a, interpolation="lanczos"); ax.set_axis_off(); ax.set_anchor("C")
    return ax


def _dots(labels, cols):
    return [Line2D([], [], ls="", marker="o", ms=4, mfc=c, mec="none", label=l) for l, c in zip(labels, cols)]


def _tint(c, f):
    from matplotlib.colors import to_rgb
    return tuple(1 - f * (1 - v) for v in to_rgb(c))


def a_tree(w=72, h=50):
    """3A: SCIMAP protein gating tree (structure and gate markers from preprint Ext 5a), redrawn with elbow edges in
    mm coordinates; leaves in lineage colours (light fill, coloured outline)."""
    fig = plt.figure(figsize=(w * st.MM, h * st.MM))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
    ax.set_xlim(0, w); ax.set_ylim(0, h)
    L, G = st.LINEAGE_COL, "0.4"
    s = h / 50
    X1, X2 = 14, 37
    # 2026-11-23b: all eight SCIMAP labels shown. Cells that pass a parent gate but no child gate keep the parent
    # label: "Immune" (-> immune, other) and, for non-immune cells, "Stroma" (-> stromal); H_maxfuse PRT_MAP.
    nodes = {"all": (0, 23.5 * s, "all cells", G), "imm": (X1, 34 * s, "immune", G), "non": (X1, 13.5 * s, "non-immune", G),
             "mye": (X2, 43.5 * s, "myeloid", L["Myeloid"]), "T": (X2, 37 * s, "T cells", L["Lymphoid-T"]),
             "B": (X2, 30.5 * s, "B cells", L["Lymphoid-B"]), "imo": (X2, 24 * s, "immune, other", L["Immune-Other"]),
             "endo": (X2, 17 * s, "endothelial", L["Endothelial"]),
             "epi": (X2, 10 * s, "epithelial", L["Epithelial"]), "str": (X2, 3 * s, "stromal", L["Mesenchymal-Stromal"]),
             "dc": (w - 13.2, 43.5 * s, "dendritic\ncells", L["Lymphoid-DC"])}
    edges = [("all", "imm", "CD45+"), ("all", "non", "CD45−"), ("imm", "mye", "CD14+\nCD16+"), ("imm", "T", "CD3+"),
             ("imm", "B", "CD19+\nCD20+"), ("imm", "imo", "none"), ("non", "endo", "ICAM1+\nCD31+"), ("non", "epi", "EpCAM+"),
             ("non", "str", "none"), ("mye", "dc", "CD11c+\nHLA-DR+")]
    box = {}
    for k, (x, y, lab, col) in nodes.items():
        leaf = col != G
        box[k] = ax.text(x + 1, y, lab, ha="left", va="center", fontsize=7, linespacing=1, color="k", zorder=3,
                         bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.5", lw=.9, ec=col,
                                   fc=_tint(col, .22) if leaf else "white"))
    fig.canvas.draw()
    inv = ax.transData.inverted()
    ext = {k: inv.transform(t.get_bbox_patch().get_window_extent()) for k, t in box.items()}
    for a_, b_, lab in edges:
        x0, y0 = ext[a_][1, 0], nodes[a_][1]
        x1, y1 = ext[b_][0, 0], nodes[b_][1]
        xt = x0 + 1.2
        ax.plot([x0, xt, xt], [y0, y0, y1], color=G, lw=.6, solid_capstyle="butt")
        ax.annotate("", (x1, y1), (xt, y1), arrowprops=dict(arrowstyle="-|>", lw=.6, color=G, mutation_scale=5,
                                                             shrinkA=0, shrinkB=0))
        if a_ == "all":  # CD45 split: label beside the trunk, saves width
            ax.text(xt - .6, (y0 + y1) / 2, lab, fontsize=6.5, color="0.15", ha="right", va="center")
        elif b_ == "epi":  # no room between trunk and box: gate printed right of the leaf
            ax.text(ext[b_][1, 0] + .8, y1, lab, fontsize=6.5, color="0.15", ha="left", va="center")
        elif b_ in ("imo", "str"):  # one-line labels sit on their arrow, right-aligned to the box
            ax.text(x1 - .4, y1 + .5, lab, fontsize=6.5, color="0.15", ha="right", va="bottom")
        elif b_ == "endo":
            ax.text(x1 - .4, y1 + .6, lab, fontsize=6.5, color="0.15", ha="right", va="bottom", linespacing=1)
        else:
            ax.text((xt + x1) / 2, y1 + .6, lab, fontsize=6.5, color="0.15", ha="center", va="bottom", linespacing=1)
    return save(fig, "v3_F3_A_gating_tree")


ORG_KEY = [["APE", "BM", "COL"], ["ILE", "LIV", "LN"], ["PANC", "PROS", "STO"]]
LIN_KEY_B = [["Endothelial", "Epithelial", "Erythroid", "Immune-Other"],
             ["Lymphoid-B", "Lymphoid-DC", "Lymphoid-Other", "Lymphoid-Plasma"],
             ["Lymphoid-T", "Mesenchymal-Stromal", "Mixed", "Myeloid"], ["Neuronal-Glial", "Stem"]]  # source layout
LIN_ORDER_B = ["Endothelial", "Epithelial", "Erythroid", "Mesenchymal-Stromal", "Neuronal-Glial", "Stem",
               "Lymphoid-B", "Lymphoid-T", "Lymphoid-Plasma", "Lymphoid-DC", "Lymphoid-Other", "Myeloid",
               "Immune-Other", "Mixed"]


def b_umap(w=94, h=50):
    """3B: preprint 4a UMAPs; titles and both keys redrawn (organ / lineage colours sampled from the source dots)."""
    src = bf.NAT / "Fig4.png"
    full = _img(src, (.094, 0, .54, .262))
    H_, W_ = full.shape[:2]  # source key dots, as fractions of this crop (read off the 2525 x 1103 crop)
    ocol = _sample(full, [((93 + 177 * i) / 2000, (707 + 52.5 * j) / 874) for i in range(3) for j in range(3)])
    lcol = _sample(full, [(x / 2000, (697 + 40 * j) / 874) for x, col in zip([737, 1065, 1393, 1717], LIN_KEY_B)
                          for j in range(len(col))])
    umap = full[int(.135 * H_):int(.75 * H_)]
    fig = plt.figure(figsize=(w * st.MM, h * st.MM))
    top = 1 - 3.6 / h
    ih = (w * umap.shape[0] / umap.shape[1]) / h
    _show(fig, [0, top - ih, 1, ih], umap)
    for x, t in zip([.16, .5, .84], ["organ", "protein label", "protein+RNA label (broad)"]):
        fig.text(x, top + .005, t, ha="center", va="bottom", fontsize=7)
    orgs = [o for c in ORG_KEY for o in c]
    lc = dict(zip([l for c in LIN_KEY_B for l in c], lcol))
    lins, lcol = LIN_ORDER_B, [lc[l] for l in LIN_ORDER_B]
    ky = top - ih - .015
    # 2026-11-23b: key headers; organ dots lightened to the map's pastel tone (source key dots print darker than
    # the alpha-blended map); DCs named as in the gating tree (a myeloid branch), not "Lymphoid-DC"
    fig.legend(handles=_dots(orgs, [_tint(c, .7) for c in ocol]), loc="upper left", bbox_to_anchor=(0, ky), ncol=2,
               fontsize=6.5, title="organ", title_fontsize=6.5, alignment="left",
               handletextpad=.1, columnspacing=.6, labelspacing=.25, borderaxespad=0)
    fig.legend(handles=_dots([LIN_SHOW.get(l, l) for l in lins], lcol),
               loc="upper right", bbox_to_anchor=(1, ky), ncol=3, fontsize=6.5, title="lineage (protein and protein+RNA)",
               title_fontsize=6.5, alignment="left", handletextpad=.1, columnspacing=.5,
               labelspacing=.25, borderaxespad=0)
    return save(fig, "v3_F3_B_umaps")


LIN_SHOW = {"Mesenchymal-Stromal": "Mesench.-stromal", "Lymphoid-DC": "Dendritic cells", "None": "unlabeled"}
LIN_KEY_C = ["Endothelial", "Epithelial", "Erythroid", "Lymphoid-B", "Lymphoid-DC", "Lymphoid-Other", "Lymphoid-Plasma",
             "Lymphoid-T", "Mesenchymal-Stromal", "Myeloid", "Neuronal-Glial", "None", "Stem"]


def c_maps(w=112, h=96):
    """3C: preprint 4d RNA vs protein lineage maps; organ headers and row labels in the Figure 1E style, key redrawn
    below the maps (r8: panel widened, maps fill the width)."""
    full = _img(bf.NAT / "Fig4.png", (.493, .265, .995, .611))
    H_, W_ = full.shape[:2]
    lcol = _sample(full, [(1555 / 2000, (272 + 42.33 * j) / 1026) for j in range(13)])
    maps = full[int(78 / 1026 * H_):, int(72 / 2000 * W_):int(1528 / 2000 * W_)]
    fig = plt.figure(figsize=(w * st.MM, h * st.MM))
    lw_ = 4.0 / w  # row-label strip (fraction)
    top = 1 - 4.0 / h
    iw = 1 - lw_
    ih = min(top - 13.0 / h, iw * w * maps.shape[0] / maps.shape[1] / h)  # leave ~13 mm for the key
    iw = ih * h * maps.shape[1] / maps.shape[0] / w
    _show(fig, [lw_, top - ih, iw, ih], maps)
    for i, o in enumerate(["PROS", "STO", "APE"]):
        fig.text(lw_ + iw * (i + .5) / 3, top + .01, o, ha="center", va="bottom", fontsize=7.5, weight="bold",
                 color=st.ORGAN_COL[o])
    for i, r in enumerate(["RNA", "Protein"]):
        fig.text(lw_ * .45, top - ih * (i + .5) / 2, r, rotation=90, ha="center", va="center", fontsize=7, weight="bold")
    fig.legend(handles=_dots([LIN_SHOW.get(l, l) for l in LIN_KEY_C], lcol),
               loc="upper left", bbox_to_anchor=(lw_, top - ih - 1.5 / h), ncol=4, fontsize=6.5,
               handletextpad=.1, labelspacing=.3, columnspacing=.8, borderaxespad=0)
    return save(fig, "v3_F3_C_maps")


LIN_KEY_D = ["Lymphoid-B", "Lymphoid-DC", "Endothelial", "Epithelial", "Lymphoid-Other", "Myeloid",
             "Mesenchymal-Stromal", "Lymphoid-T"]


# 2026-11-23b: the protein-only map uses the eight SCIMAP labels; key named as the gating-tree leaves (Figure 3A)
D_SHOW = {"Lymphoid-B": "B cells", "Lymphoid-DC": "dendritic cells", "Endothelial": "endothelial",
          "Epithelial": "epithelial", "Lymphoid-Other": "immune, other", "Myeloid": "myeloid",
          "Mesenchymal-Stromal": "stromal", "Lymphoid-T": "T cells"}


def d_annot(w=54, h=96):
    """3D: preprint 4c protein-only vs protein+RNA maps, stacked full width; key below (r8: narrower slot).
    The 46-type fine key (~4 pt) is dropped (r7 designer); the 8-lineage key is redrawn from sampled source dots."""
    full = _img(bf.NAT / "Fig4.png", (.09, .265, .4895, .611))
    H_, W_ = full.shape[:2]
    S = 2000, 1289  # display frame the coordinates were read in
    lcol = _sample(full, [(x / S[0], y / S[1]) for x in (1300, 1600) for y in (378, 428, 478, 527)])
    m1 = full[int(155 / S[1] * H_):int(648 / S[1] * H_), int(28 / S[0] * W_):int(1262 / S[0] * W_)]
    m2 = full[int(768 / S[1] * H_):int(1262 / S[1] * H_), int(28 / S[0] * W_):int(1262 / S[0] * W_)]
    fig = plt.figure(figsize=(w * st.MM, h * st.MM))
    y = 1 - 4.0 / h
    mw = min(w, (h - 40.0) / 2 * m1.shape[1] / m1.shape[0])  # map width (mm): leave ~30 mm for key + note
    for m, ttl in [(m1, "protein-only labels (8 lineages)"), (m2, "protein+RNA labels (46 fine types)")]:
        ih = mw * m.shape[0] / m.shape[1] / h
        fig.text(.5, y + .004, ttl, ha="center", va="bottom", fontsize=7)
        _show(fig, [(1 - mw / w) / 2, y - ih, mw / w, ih], m)
        y -= ih + 6.0 / h
    y += 6.0 / h
    fig.legend(handles=_dots([D_SHOW[l] for l in LIN_KEY_D], lcol),
               loc="upper left", bbox_to_anchor=((1 - mw / w) / 2, y - 2.0 / h), ncol=2, fontsize=6.5, title="top map", title_fontsize=6.5,
               alignment="left", handletextpad=.1, labelspacing=.3, columnspacing=.8, borderaxespad=0)
    fig.text((1 - mw / w) / 2, y - 19.0 / h, "bottom map: fine RNA cell types\ntransferred via MaxFuse; 46-type\nkey not shown (see legend)",
             ha="left", va="top", fontsize=6.5, color="0.3", linespacing=1.15)
    return save(fig, "v3_F3_D_annotation")


def spec():
    import fig4_v3 as F4  # late import: fig4_v3 imports this module
    N = bf.NAT
    h1, h2, hr = 54, 88, 66  # row heights (mm); r9: C ~1.7x its r7 area, width back to D
    R = "REDRAWN"
    return {3: ("RNA cell-type labels transfer to protein in gut and prostate", [
        [bf.P("A", a_tree(72, h1), w=72, status=R, note="tree from preprint Ext 5a"),
         bf.P("B", b_umap(94, h1), w=94, status="CROP + keys redrawn", note="preprint 4a")],
        [bf.P("C", c_maps(100, h2), w=100, status="CROP + labels redrawn", note="preprint 4d"),
         bf.P("D", d_annot(66, h2), w=66, status="CROP + key redrawn", note="preprint 4c")],
        [bf.P("E", g_composition(96, hr), w=96, status=R, note="H_maxfuse M1"),
         bf.P("F", F4.f_genes(F4.kappa_table(), 70, hr), w=70, status=R, note="H_maxfuse M1")],
    ])}

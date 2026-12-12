"""Figure 5 (v4; was Figure 6 v3): lymphoid follicles. spec() -> {5: (title, rows)}.
v4: every panel lettered; egress gradient (f_egress) and plasma share by niche (f_pc_fraction) -> Figure S8 (supp5_v3; S8 before v6).

A-C, 3i and G are crops of preprint Fig 3 with the old letter cut outside the crop (blanks only on white margin).
D, E, F (+ IgG-only, PC fraction) are redrawn from C_gc tables at slot size; organs use style.ORGAN_COL.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import itertools as it
from scipy.stats import mannwhitneyu, fisher_exact, kruskal
from statsmodels.stats.multitest import multipletests
import style
from style import panel_fig, ORGAN_COL
import build_figures as bf
from fig5_v3 import cut

C = bf.AN / "C_gc"
T, OUTC = C / "tables", C / "cayuga/out"
FIG3 = bf.NAT / "Fig3.png"
GI = ["APE", "ILE", "COL"]
ISO = ["IGHA1", "IGHG1", "IGHG2", "IGHM", "IGHD"]


def _save(fig, name):
    p = bf.PAN / f"{name}.png"
    fig.savefig(p, dpi=600)
    style.plt.close(fig)
    return p


def overlay(name, src, w, whites=(), texts=()):
    """Redraw a crop at its printed width w (mm): white out `whites` (x0, y0, x1, y1 crop fractions, y down) and
    write `texts` (x, y, str, kw) at true point size. r7: relabels / recolours raster crops."""
    from PIL import Image
    im = Image.open(src)
    fig = style.plt.figure(figsize=(w * style.MM, w * im.height / im.width * style.MM))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
    ax.imshow(im, extent=(0, 1, 1, 0), interpolation="lanczos", aspect="auto"); ax.set_xlim(0, 1); ax.set_ylim(1, 0)
    for x0, y0, x1, y1 in whites:
        ax.add_patch(style.plt.Rectangle((x0, y0), x1 - x0, y1 - y0, color="white", lw=0))
    for x, y, t, kw in texts:
        ax.text(x, y, t, **{"fontsize": 7, **kw})
    return _save(fig, name)


def _debar(src, bands=((93, 124), (779, 809))):
    """2026-11-23b: the ~3-pt percentages printed inside the niche-composition bars of the C graphs are removed by
    setting each pixel column of the bar band to its most common colour (segment colours, gaps and frames survive)."""
    from PIL import Image
    a = np.asarray(Image.open(src).convert("RGB")).copy()
    for y0, y1 in bands:
        band = a[y0:y1]
        for x in range(a.shape[1]):
            v, n = np.unique(band[:, x], axis=0, return_counts=True)
            col = v.sum(1) < 720  # non-white entries; a segment colour wins if it fills >= 30% of the column
            band[:, x] = v[col][n[col].argmax()] if col.any() and n[col].max() >= .3 * len(band) else v[n.argmax()]
    p = Path(src).with_name(Path(src).stem + "_nopct.png")
    Image.fromarray(a).save(p)
    return p


def _relabel(src, boxes):
    """2026-11-24: erase label text (dark-grey pixels, dilated) inside `boxes` (x0, y0, x1, y1 px) and inpaint it, so the
    labels that sat on top of nodes can be redrawn beside them."""
    from PIL import Image
    from scipy.ndimage import binary_dilation
    from skimage.restoration import inpaint_biharmonic
    a = np.asarray(Image.open(src).convert("RGB")).copy()
    m = np.zeros(a.shape[:2], bool)
    for x0, y0, x1, y1 in boxes:
        r = a[y0:y1, x0:x1].astype(int)
        m[y0:y1, x0:x1] = (r.max(2) - r.min(2) < 30) & (r.mean(2) < 135)
    m = binary_dilation(m, iterations=2)
    m[int(228 * 1.1925):int(266 * 1.1925), int(634 * 1.1925):int(676 * 1.1925)] = True  # text fragments over the two panel frames
    out = (inpaint_biharmonic(a, m, channel_axis=-1) * 255).round().astype(np.uint8)
    ya, yb, xa, xb = int(228 * 1.1925), int(266 * 1.1925), int(634 * 1.1925), int(676 * 1.1925)
    out[ya:yb, xa:xb] = out[ya - 2, xa:xb]  # the frames are vertical lines: repeat the row above
    p = Path(src).with_name(Path(src).stem + "_relab.png")
    Image.fromarray(out).save(p)
    return p


def vstack(name, src, boxes, gap=.004):
    """Crop several (x0, y0, x1, y1) source-fraction boxes and stack them vertically (white gap)."""
    from PIL import Image
    im = Image.open(src).convert("RGB")
    W, H = im.size
    parts = [im.crop((int(b[0] * W), int(b[1] * H), int(b[2] * W), int(b[3] * H))) for b in boxes]
    g = int(gap * H)
    out = Image.new("RGB", (max(q.width for q in parts), sum(q.height for q in parts) + g * (len(parts) - 1)), "white")
    y = 0
    for q in parts:
        out.paste(q, (0, y)); y += q.height + g
    p = bf.PAN / f"{name}.png"
    out.save(p)
    return p


def _strip(ax, x, v, col, w=.13, s=9):
    ax.scatter(x + np.random.default_rng(len(v)).uniform(-w, w, len(v)), v, s=s, color=col, lw=0, zorder=3)


def _q(q):
    return "ns" if q >= .05 else ("q < 0.001" if q < .001 else f"q = {q:.3f}")


def _bracket(ax, a, b, y, q, dy=.02, fs=6.5, short=False):
    t = _q(q)
    t = t.replace("q = ", "").replace("q ", "") if short else t
    ax.plot([a, a, b, b], [y - dy, y, y, y - dy], color="k", lw=.5, clip_on=False)
    ax.text((a + b) / 2, y, t, ha="center", va="bottom", fontsize=fs, clip_on=False)


def _mwu_bh(pairs):
    """pairs: [(x, y)] -> BH q of two-sided exact Mann-Whitney U (donors as units)."""
    p = [mannwhitneyu(x, y, alternative="two-sided", method="exact").pvalue for x, y in pairs]
    return multipletests(p, method="fdr_bh")[1]


def d_composition(w, h):
    d = pd.read_csv(T / "C1_gc_composition.csv")
    p = d[d.scope == "per_GC"].pivot(index="unit", columns="cell_type", values="frac").fillna(0)
    order = ["GCBC", "NBC/MBC", "PC", "FDC", "TC_CD4", "TC_CD8", "macro", "ILC"]
    p = p[order + [c for c in p.columns if c not in order]]
    lab = {"GCBC": "GC B", "NBC/MBC": "naive/memory B", "PC": "plasma", "FDC": "FDC", "TC_CD4": "CD4 T",
           "TC_CD8": "CD8 T", "macro": "macrophage", "ILC": "ILC", "DC": "DC", "PDC": "pDC", "gran": "granulocyte",
           "mast": "mast", "mono": "monocyte"}
    cols = dict(zip(p.columns, ["#f2a6c8", "#c51b7d", "#7b7b9e", "#2e9e5b", "#8c4a3a", "#d6a07a", "#c9302c",
                                "#45c1d1", "#8cc152", "#b8e186", "#fdae61", "#e8d33f", "#f46d43"]))
    fig, ax = panel_fig(w, h)
    bot = np.zeros(len(p))
    for c in p.columns:
        ax.bar(range(len(p)), p[c], bottom=bot, width=.8, color=cols[c], label=lab[c]); bot += p[c].values
    ax.set_xticks(range(len(p)), [u.split("-GC")[1] for u in p.index])
    for t, u in zip(ax.get_xticklabels(), p.index):
        t.set_color(ORGAN_COL[u.split("-")[0]])
    for x_, og in [(.5, "APE"), (5, "LN")]:
        ax.annotate(og, (x_, 0), xycoords=("data", "axes fraction"), xytext=(0, -13), textcoords="offset points",
                    color=ORGAN_COL[og], ha="center", va="top")
    ax.set_ylim(0, 1); ax.set_xlim(-.6, len(p) - .4)
    ax.set_ylabel("fraction of GC-region cells")
    ax.set_title("GC-region composition\n(1 donor per organ)", fontsize=7)
    # r7: panel is narrow (50 mm) -> key below the bars
    ax.legend(bbox_to_anchor=(.42, -.2), loc="upper center", handlelength=.8, fontsize=6.5, labelspacing=.2,
              borderaxespad=0, ncol=2, columnspacing=.6, handletextpad=.3)
    fig.subplots_adjust(left=.19, right=.98, top=.9, bottom=.42)
    return _save(fig, "v3_F6_D_per_gc_composition")


def e_isotype(w, h):
    d = pd.read_csv(T / "C2_isotype_fractions_LN_vs_APE.csv")
    d = d[d.scope == "focus_GC(Fig3k)"]
    CT = [("all_types", "All cells"), ("PC", "Plasma cells"), ("GCBC", "GC B cells"), ("NBC/MBC", "Naive/memory B")]
    # Fisher's exact LN vs APE per cell type x isotype on detected-cell counts (cells; 1 donor per organ), and LN vs
    # depth-matched APE (thinned fraction x APE n, rounded: expected counts); BH over all tests in the panel.
    tests = []
    for ct, _ in CT:
        L, A = (d[(d.organ == og) & (d.cell_type == ct)].iloc[0] for og in ["LN", "APE"])
        th = d[(d.organ == "APE") & d.cell_type.str.startswith(f"{ct}_thinned")]
        for g in ISO:
            kl = round(L[g] * L.n)
            for kind, fa in [("obs", A[g])] + ([("thin", th.iloc[0][g])] if len(th) else []):
                ka = round(fa * A.n)
                tests.append((ct, g, kind, fisher_exact([[kl, L.n - kl], [ka, A.n - ka]])[1]))
    qs = multipletests([t[3] for t in tests], method="fdr_bh")[1]
    Q = {t[:3]: q for t, q in zip(tests, qs)}
    for t, q in zip(tests, qs):
        print(f"  5G Fisher {t[0]:9s} {t[1]} LN vs APE-{t[2]}: P = {t[3]:.2g}, q = {q:.2g}")
    fig, axes = panel_fig(w, h, ncols=4, sharey=True)
    x = np.arange(len(ISO))
    for ax, (ct, name) in zip(axes, CT):
        for i, og in enumerate(["LN", "APE"]):
            r = d[(d.organ == og) & (d.cell_type == ct)].iloc[0]
            ax.bar(x + (i - .5) * .4, [100 * r[g] for g in ISO], .4, color=ORGAN_COL[og],
                   label=f"{og}" if ct == "all_types" else None)
        th = d[(d.organ == "APE") & d.cell_type.str.startswith(f"{ct}_thinned")]
        if len(th):
            ax.scatter(x + .2, [100 * th.iloc[0][g] for g in ISO], marker="_", s=40, lw=1, color="k", zorder=3,
                       label="APE depth-matched" if ct == "PC" else None)
        ax.set_xticks(x, ISO, rotation=60, ha="right", rotation_mode="anchor")
        n = {og: int(d[(d.organ == og) & (d.cell_type == ct)].n.iloc[0]) for og in ["LN", "APE"]}
        ax.set_title(f"{name}\n{n['LN']:,} / {n['APE']:,}", fontsize=6.5)
        # r7 (editor): cell-level Fisher q values moved to the legend; donor-level evidence is panel F
        ax.set_ylim(0, 100); ax.set_yticks([0, 50, 100])

    axes[0].set_ylabel("% cells detected")
    fig.text(.01, .995, "Cell level, 1 donor per organ", fontsize=7, va="top")
    fig.legend(*[sum(z, []) for z in zip(axes[0].get_legend_handles_labels(), axes[1].get_legend_handles_labels())],
               loc="upper right", ncol=3, fontsize=6.5, handlelength=1, borderaxespad=0, columnspacing=.8)
    fig.subplots_adjust(left=.13, right=.965, top=.76, bottom=.24, wspace=.14)
    return _save(fig, "v3_F6_E_isotype_within_celltype")


def e_pc_donor(w, h):
    d = pd.read_csv(T / "C2b_pc_isotype_per_donor_all_organs.csv")
    # v5: marker-defined PCs (PC_marker), the population behind the REPORT's 0.14 vs 0.64, P = 0.002 (PC_label gives 0.024)
    d = d[d["mask"] == "PC_marker"]
    mets = [("dom_IGHA1", "IgA1-\ndominant"), ("dom_IGHG1", "IgG1-\ndominant")]  # v7: IgM-dominant dropped (1 of 6 pairs)
    org = ["LN", "APE", "ILE", "COL"]
    # all 6 organ pairs per class, exact two-sided Mann-Whitney on donors, BH over the 18 tests; non-overlapping
    # brackets share a level
    pairs = [(0, 1), (2, 3), (1, 2), (0, 2), (1, 3), (0, 3)]
    lev = [0, 0, 1, 2, 3, 4]
    v = {(m, og): d[d.organ == og][m].values for m, _ in mets for og in org}
    # BH stays over the original 18 tests (IgA1, IgG1, IgM x 6 pairs) so q matches the legend / earlier versions
    allm = [m for m, _ in mets] + ["dom_IGHM"]
    v.update({("dom_IGHM", og): d[d.organ == og]["dom_IGHM"].values for og in org})
    qs = _mwu_bh([(v[m, org[a]], v[m, org[b]]) for m in allm for a, b in pairs]).reshape(len(allm), len(pairs))
    fig, ax = panel_fig(w, h)
    xo = lambda k, i: k + (i - 1.5) * .21
    for k, (m, _) in enumerate(mets):
        for i, og in enumerate(org):
            xx = xo(k, i)
            _strip(ax, xx, v[m, og], ORGAN_COL[og], w=.05, s=7)
            ax.hlines(np.median(v[m, og]), xx - .08, xx + .08, color="k", lw=.8, zorder=4)
        y0 = max(max(v[m, og]) for og in org) + .1
        for (a, b), q in zip(pairs, qs[k]):
            print(f"  5F MWU {m} {org[a]} vs {org[b]}: q = {q:.3g}")
        # r7: <= 2 brackets per panel -> one per class, LN vs the gut organs (largest of the three BH q);
        # gut-gut pairs are in the legend
        qg = max(q for (a, b), q in zip(pairs, qs[k]) if a == 0)
        print(f"  5F {m}: LN vs each gut organ, max q = {qg:.3g}")
        xl, xa, xc = xo(k, 0), xo(k, 1), xo(k, 3)
        xm = (xa + xc) / 2
        ax.plot([xl, xl, xm, xm], [y0 - .04, y0, y0, y0 - .04], color="k", lw=.5, clip_on=False)
        ax.plot([xa, xc], [y0 - .04] * 2, color="k", lw=.5, clip_on=False)
        ax.text((xl + xm) / 2, y0 + .01, f"LN vs gut\nq ≤ {qg:.3f}", ha="center", va="bottom", fontsize=6.5)
    print("  5F IgM-dominant (not drawn) q =", dict(zip([f"{org[a]}-{org[b]}" for a, b in pairs], np.round(qs[2], 3))))
    for i, og in enumerate(org):
        n = (d.organ == og).sum()
        ax.scatter([], [], s=9, color=ORGAN_COL[og], label=f"{og} ({n})")
    ax.set_xticks(range(len(mets)), [m[1] for m in mets])
    ax.set_ylim(0, 1.45); ax.set_yticks([0, .5, 1]); ax.set_xlim(-.45, len(mets) - .55)
    ax.set_ylabel("fraction of plasma cells")
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(.45, 1.0), fontsize=6.5, handletextpad=0, columnspacing=.5,
              borderaxespad=0, title="Plasma cells per donor (n donors)", title_fontsize=7)
    fig.subplots_adjust(left=.17, right=.99, top=.74, bottom=.15)
    ax.spines.left.set_bounds(0, 1)
    return _save(fig, "v3_F6_E_pc_isotype_per_donor")


def f_egress(w, h):
    e = pd.read_csv(OUTC / "egress_per_unit_niche.csv")
    e = e[e["mask"] == "IGHpos(original)"]
    s = pd.read_csv(T / "C3_egress_robustness_stats.csv")
    s = s[(s["mask"] == "IGHpos(original)") & (s.variant == "original") & (s.level == "unit")].set_index("organ")
    niches = ["LP-distal", "GALT-edge", "GALT-interior"]
    fig, ax = panel_fig(w, h)
    for og in GI:
        g = e[e.organ == og].groupby("niche").original
        m, se = g.mean()[niches], g.sem()[niches]
        ax.fill_between(range(3), m - se, m + se, color=ORGAN_COL[og], alpha=.2, lw=0)
        ax.plot(range(3), m, "-o", ms=3, color=ORGAN_COL[og],
                label=f"{og}  R² {s.loc[og, 'R2']:.2f}, Δ {s.loc[og, 'delta']:.2f}")
    ax.axhline(0, color="0.6", lw=.5, ls="--")
    ax.set_xticks(range(3), ["LP-distal", "edge", "interior"])
    ax.set_xlabel("GALT niche", labelpad=1)
    ax.set_ylabel("egress score\n(CXCR4 − CXCR5 − GPR183)")
    # v7: between-organ test dropped from the panel (lead: descriptive)
    ax.set_title(f"IGH+ egress score rises toward\nthe GALT interior (Δ {s.loc[GI, 'delta'].min():.2f}–{s.loc[GI, 'delta'].max():.2f})", fontsize=7)
    ax.legend(loc="upper left", fontsize=6, handlelength=1, borderaxespad=0, labelspacing=.2)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.45)  # headroom: legend above the curves
    fig.subplots_adjust(left=.24, right=.93, top=.8, bottom=.2)
    return _save(fig, "v3_F6_F_egress_gradient")


def f_igg_only(w, h):
    """Pure-IgG fraction of IgG/IgA+ cells, GALT interior, per donor (units averaged within donor)."""
    i = pd.read_csv(OUTC / "isotype_per_unit_niche.csv")
    g = i[(i.niche == "GALT-interior") & (i["mask"] == "all_cells(original)")]
    g = g.groupby(["organ", "sample"]).frac_pure_igg.mean()
    q = pd.read_csv(T / "C4_pure_igg_galt_interior.csv")
    q = q[(q["mask"] == "all_cells(original)") & (q.level == "donor") & (q.metric == "frac_pure_igg")].iloc[0]
    assert abs(g["APE"].median() - q.APE_median) < 1e-9  # same numbers as the C4 table / text (0.49)
    fig, ax = panel_fig(w, h)
    for k, og in enumerate(GI):
        v = g[og].values
        _strip(ax, k, v, ORGAN_COL[og])
        ax.hlines(np.median(v), k - .25, k + .25, color="k", lw=1, zorder=4)
    # all 3 pairs: exact two-sided Mann-Whitney on donors, BH within panel; must equal the C4 table
    qq = _mwu_bh([(g["APE"], g["ILE"]), (g["APE"], g["COL"]), (g["ILE"], g["COL"])])
    assert np.allclose(qq, [q.q_APE_ILE, q.q_APE_COL, q.q_ILE_COL])
    print("  5E MWU donors APE-ILE/APE-COL/ILE-COL q =", np.round(qq, 3))
    for (a, b), qv, y in zip([(0, 1), (0, 2), (1, 2)], qq, [.6, .74, .71]):
        if qv < .05:  # v7: ns pairs reported in the legend only
            _bracket(ax, a, b, y, qv)
    ax.set_xticks(range(3), [f"{og}\n{np.median(g[og]):.2f}\nn = {len(g[og])}" for og in GI])
    for t, og in zip(ax.get_xticklabels(), GI):
        t.set_color(ORGAN_COL[og])
    ax.set_ylim(0, .92); ax.set_xlim(-.5, 2.5); ax.tick_params(axis="x", labelsize=6.5)
    ax.set_ylabel("IgG-only fraction", labelpad=1)
    ax.set_title("GALT interior,\nper donor", fontsize=7)
    fig.subplots_adjust(left=.3, right=.98, top=.83, bottom=.24)
    return _save(fig, "v3_F6_F_igg_only_per_donor")


def f_pc_fraction(w, h):
    d = pd.read_csv(T / "C3_PC_fraction_among_IGHpos_by_niche.csv")
    niches = ["LP-distal", "GALT-edge", "GALT-interior"]
    fig, ax = panel_fig(w, h)
    for k, og in enumerate(GI):
        r = d[d.organ == og].set_index("niche").loc[niches]
        ax.bar(np.arange(3) + (k - 1) * .27, 100 * r["mean"], .27, yerr=100 * r["std"] / np.sqrt(r["count"]),
               color=ORGAN_COL[og], label=og, error_kw=dict(lw=.6, capsize=1))
    # v7: descriptive (no between-organ test)
    ax.set_ylim(0, 27)
    ax.set_xticks(range(3), ["LP-distal", "GALT\nedge", "GALT\ninterior"])
    ax.set_ylabel("plasma cells (% of IGH+)", labelpad=1)
    ax.set_title("Plasma cells are few\nin GALT interior", fontsize=7)
    ax.legend(loc="upper right", fontsize=6.5, handlelength=.8, borderaxespad=0)
    fig.subplots_adjust(left=.24, right=.98, top=.82, bottom=.2)
    return _save(fig, "v3_F6_F_pc_fraction_by_niche")


EG_VARS = [("original", "original score"), ("LOO_noCXCR4", "without CXCR4"), ("LOO_noCXCR5", "without CXCR5"),
           ("LOO_noGPR183", "without GPR183"), ("extended", "+KLF2, SELL, CCR7"), ("extended_noSELL_CCR7", "+KLF2"),
           ("CXCR4_only", "CXCR4 only"), ("KLF2_only", "KLF2 only")]


def f_egress_robust(w, h):
    """S9H (v6): egress-score robustness redrawn from per-section values (replaces the 3x6 C3 PNG grid).
    Δ = GALT interior − LP-distal per section; mean ± s.e.m.; filled = Wilcoxon signed-rank (sections) BH q < 0.05
    over all 48 tests in the panel. Must match C3_egress_robustness_stats.csv (unit level)."""
    from scipy.stats import wilcoxon
    e = pd.read_csv(OUTC / "egress_per_unit_niche.csv")
    st = pd.read_csv(T / "C3_egress_robustness_stats.csv").query("level == 'unit'").set_index(["mask", "variant", "organ"])
    masks = [("IGHpos_nonPC", "non-plasma IGH+ cells"), ("IGHpos_PC_label", "plasma cells")]
    rows = []
    for mk, _ in masks:
        for v, _ in EG_VARS:
            for og in GI:
                p = e[(e["mask"] == mk) & (e.organ == og)].pivot_table(index="unit_id", columns="niche", values=v)
                d = (p["GALT-interior"] - p["LP-distal"]).dropna()
                r = dict(mask=mk, variant=v, organ=og, m=d.mean(), se=d.sem(), n=len(d), p=wilcoxon(d).pvalue)
                ref = st.loc[(mk, v, og)]
                assert np.isclose(r["m"], ref.delta) and np.isclose(r["p"], ref.delta_wilcoxon_p), (mk, v, og)
                rows.append(r)
    r = pd.DataFrame(rows)
    r["q"] = multipletests(r.p, method="fdr_bh")[1]
    print("  S9H Wilcoxon (sections) BH q<0.05:", r[r.q < .05].groupby("mask").size().to_dict(),
          "of", len(r) // 2, "per mask; n sections", r.groupby("organ").n.max().to_dict())
    fig = style.plt.figure(figsize=(w * style.MM, h * style.MM))
    axs = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=.35, right=.98, top=.8, bottom=.17, wspace=.12)
    y0 = np.arange(len(EG_VARS))
    for ax, (mk, lab) in zip(axs, masks):
        for k, og in enumerate(GI):
            g = r[(r["mask"] == mk) & (r.organ == og)].set_index("variant").loc[[v for v, _ in EG_VARS]]
            yy = y0 + (k - 1) * .25
            ax.errorbar(g.m, yy, xerr=g.se, fmt="none", ecolor=ORGAN_COL[og], elinewidth=.6, capsize=0)
            sig = (g.q < .05).values
            ax.scatter(g.m[sig], yy[sig], s=10, color=ORGAN_COL[og], lw=.6, zorder=3)
            ax.scatter(g.m[~sig], yy[~sig], s=10, facecolor="white", edgecolor=ORGAN_COL[og], lw=.6, zorder=3)
        ax.axvline(0, color="0.6", lw=.5, ls="--")
        for yy in y0[:-1] + .5:
            ax.axhline(yy, color="0.92", lw=.4, zorder=0)
        ax.set_title(lab, fontsize=7)
        ax.set_xlabel("Δ egress score", labelpad=1)
        ax.tick_params(axis="y", length=0)
    axs[0].set_yticks(y0, [t for _, t in EG_VARS]); axs[0].set_ylim(len(EG_VARS) - .5, -.5)
    hs = [style.plt.Line2D([], [], ls="", marker="o", ms=3, color=ORGAN_COL[og]) for og in GI]
    fig.legend(hs, GI, loc="upper right", ncol=3, fontsize=6.5, borderaxespad=.1, columnspacing=.8, handletextpad=.1)
    return _save(fig, "v3_S9_H_egress_robustness")


def a_organs(src, w, pad=270):
    """A (r8): preprint 3a schematic with arrows + labels recoloured to style.ORGAN_COL (the original used teal for
    appendix and brown for ileum, i.e. swapped vs the manuscript palette) and per-organ n (donors / samples in E, F) in a small table under the schematic.
    Recolour = hue swap inside each label/arrow box on saturated pixels (S > 40, PIL HSV), V/S kept so the arrow
    fades survive."""
    import colorsys
    from PIL import Image
    im = np.asarray(Image.open(src).convert("HSV")).copy()
    hue = lambda c: int(round(colorsys.rgb_to_hsv(*[int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)])[0] * 255))
    for og, (x0, y0, x1, y1), hr in [("COL", (230, 60, 400, 300), (136, 168)), ("ILE", (720, 350, 930, 490), (0, 40)),
                                     ("APE", (530, 690, 820, 860), (100, 140))]:
        r = im[y0:y1, x0:x1]
        m = (r[..., 1] > 40) & (r[..., 0] >= hr[0]) & (r[..., 0] < hr[1])
        r[..., 0][m] = hue(ORGAN_COL[og])
        r[..., 2][m] = np.minimum(r[..., 2][m], max(int(ORGAN_COL[og][i:i + 2], 16) for i in (1, 3, 5)))  # V <= target
    p = bf.PAN / "v3_F6_A_organs_recol.png"
    rgb = np.asarray(Image.fromarray(im, "HSV").convert("RGB")).copy()
    rgb = rgb[40:870, 150:935]  # trim white margin around the schematic
    rgb = np.concatenate([rgb, np.full((pad, rgb.shape[1], 3), 255, np.uint8)])  # white strip for the n table
    Image.fromarray(rgb).save(p)
    H, W = rgb.shape[:2]
    rows = [("COL", "7 donors, 13 samples"), ("ILE", "4 donors, 12 samples"), ("APE", "4 donors, 12 samples"),
            ("LN", "10 donors (reference)")]
    y0 = (H - pad + 20) / H; dy = 62 / H
    return overlay("v3_F6_A_organs_n", p, w, texts=[(.03, y0 + k * dy, f"{og}", dict(color=ORGAN_COL[og], va="top",
                   fontsize=6.5, weight="bold")) for k, (og, _) in enumerate(rows)] +
                  [(.2, y0 + k * dy, t, dict(color="k", va="top", fontsize=6.5)) for k, (og, t) in enumerate(rows)])


B_CT = ["Bcell", "bottom crypts", "CD4", "Cytotoxic CD8", "Endothelial", "EpiTcell mixed", "Fibroblasts", "Glial",
        "IgA plasma", "IgG plasma", "ileum crypts", "SmoothMuscle", "top_crypts", "Lymphatic Endo",
        "Lymphoid Structure Bcells", "Mast", "Mixed Immune", "Myeloids", "Naive T", "Paneth Stem"]
B_NICHE = ["epithelial", "germinal center", "lymphoid structure", "mucosa", "muscularis externa", "muscularis mucosa",
           "submucosa", "crypt-adjacent immune"]


def b_umaps(src, w, h, uh=48):
    """B (r8): preprint 3b UMAPs with both keys redrawn at 6.5 pt (the baked-in keys printed ~5.5 pt). The source key
    column (crop px 1130-1995) is cut out; the two UMAPs sit side by side (uh mm tall) and the keys are redrawn to their
    right with swatch colours sampled from the source (crop px: cell types x 1200 / 1610, niches x 1636; 76.7 px pitch)."""
    from PIL import Image
    from matplotlib.patches import Patch
    im = np.asarray(Image.open(src).convert("RGB"))
    def col(x, y):
        return "#%02x%02x%02x" % tuple(np.median(im[y - 4:y + 5, x - 4:x + 5].reshape(-1, 3), 0).astype(int))
    pitch = 76.7
    ct = [col(1200, int(168 + pitch * j)) for j in range(15)] + [col(1610, int(168 + pitch * j)) for j in range(5)]
    nc = [col(1636, int(622 + pitch * j)) for j in range(8)]
    L, R = im[:, :1130].copy(), im[:, 1995:].copy()
    for a in (L, R):  # 2026-11-23b: ~5-pt ILE/COL/APE bar tags whited, redrawn at 6.5 pt below
        a[165:365, :140] = 255
    R[400:, :60] = 255  # right edge of the old niche-key box (below the ILE/COL/APE bar labels)
    fig = style.plt.figure(figsize=(w * style.MM, h * style.MM))
    x = 0
    for a in (L, R):
        aw = uh * a.shape[1] / a.shape[0]
        ax = fig.add_axes([x / w, 1 - uh / h, aw / w, uh / h]); ax.imshow(a, interpolation="lanczos"); ax.set_axis_off()
        for yy, t in [(200, "ILE"), (265, "COL"), (330, "APE")]:
            ax.text(138, yy, t, ha="right", va="center", fontsize=6)
        x += aw + .5
    kw = dict(fontsize=6.5, handlelength=1, handleheight=.9, handletextpad=.3, labelspacing=.25, columnspacing=.6,
              borderaxespad=0, alignment="left", title_fontsize=7, frameon=False, ncol=2)
    sw = lambda labs, cs: [Patch(fc=c, ec="none", label=l) for l, c in zip(labs, cs)]
    # Mixed Immune (colon) and Mixed Lymphoids (ileum, appendix) are separate clusters drawn in one colour (#69cad4)
    # 2026-11-23b: raw cluster keys spelled out (same names in C)
    lab = {"Lymphoid Structure Bcells": "Lymphoid-structure\nB cells", "Mixed Immune": "Mixed immune /\nmixed lymphoid",
           "Bcell": "B cells", "CD4": "CD4 T", "Cytotoxic CD8": "Cytotoxic CD8 T", "EpiTcell mixed": "Epithelial–T mixed",
           "SmoothMuscle": "Smooth muscle", "top_crypts": "Top crypts", "bottom crypts": "Bottom crypts",
           "ileum crypts": "Ileum crypts", "Lymphatic Endo": "Lymphatic endo.", "Myeloids": "Myeloid",
           "Naive T": "Naive T", "Paneth Stem": "Paneth / stem", "IgA plasma": "IgA plasma", "IgG plasma": "IgG plasma"}
    fig.legend(handles=sw([lab.get(t, t) for t in B_CT], ct), loc="upper left", bbox_to_anchor=((x + .5) / w, 1),
               title="Cell types", **kw)
    fig.legend(handles=sw([t.replace("crypt-adjacent ", "crypt-adjacent\n") for t in B_NICHE], nc), loc="lower left",
               bbox_to_anchor=((x + .5) / w, 0), title="Niches (UTAG)", **kw)
    return _save(fig, "v3_F6_B_umaps_keys")


def spec():
    P = bf.P
    a = cut("v3_F6_A_organs", FIG3, (.1, .04, .3, .185))
    b = cut("v3_F6_B_umaps", FIG3, (.376, 0, 1, .225), blanks=[(.37, 0, .4, .024)])  # old "b"
    i3 = cut("v3_F6_3i_bcell_lineage", FIG3, (.03, .878, .5, 1))
    g = cut("v3_F6_G_zonation", FIG3, (.529, .572, .826, .748))  # v5: left edge past the axis ticks
    # r7: C = niche graphs only (top + bottom rows of preprint 3c), enlarged so node labels print at ~6 pt;
    # the niche maps (middle row) -> Figure S8F (supp5_v3)
    c = vstack("v3_F6_C_niche_graphs", FIG3, [(.022, .228, .495, .333), (.022, .457, .495, .567)])
    # 2026-11-22: GC-graph node "LymphoidStructure Bcells" -> "Lymphoid-structure B cells" (same name as the B key / S3
    # legend); px boxes on the 2385 x 1374 vstack. Mixed Immune (colon) / Mixed Lymphoids (ileum, appendix) are distinct
    # per-organ source clusters and keep their names.
    W_, H_ = 2385, 1374
    c = _debar(c)
    S_ = 2385 / 2000  # display-px (2000-wide preview) -> vstack px
    mv = [(245, 118, 420, 205), (485, 225, 668, 268), (1445, 312, 1582, 398)]
    c = _relabel(c, [tuple(int(v * S_) for v in b) for b in mv])
    halo = [__import__("matplotlib.patheffects", fromlist=["x"]).withStroke(linewidth=1.6, foreground="white")]
    kw_ = dict(fontsize=5.6, color="#58585a", va="center", path_effects=halo)
    moved = [(296, 160, "Mixed\nLymphoids", dict(ha="right", linespacing=1.0)),
             (492, 246, "T cell\nmixed", dict(ha="left", linespacing=1.0)),
             (1548, 346, "Mixed\nImmune", dict(ha="right", linespacing=1.0))]
    c = overlay("v3_F6_C_niche_graphs_lbl", c, 116,
                whites=[(377 / W_, 825 / H_, 724 / W_, 868 / H_), (377 / W_, 873 / H_, 488 / W_, 910 / H_)],
                texts=[(379 / W_, y / H_, t, dict(fontsize=5.6, color="#58585a", va="top"))
                       for y, t in [(826, "Lymphoid-structure"), (874, "B cells")]] +
                      [(x * S_ / W_, y * S_ / H_, t, {**kw_, **k}) for x, y, t, k in moved])
    # r7: H row labels rewritten in style.ORGAN_COL (old teal LN), plain cell-type names
    nm = {"GCBC": "GC B", "NBC/MBC": "naive/memory B", "FDC": "FDC", "PC": "plasma"}
    n = {"LN": [257, 391, 262, 490], "APE": [1430, 1262, 1040, 138]}
    ys = [.159, .224, .289, .354, .421, .486, .551, .617]
    rows = [(og, k, c_) for og in ["LN", "APE"] for k, c_ in enumerate(nm)]
    # 2026-11-23b: gene labels re-set; the raster's "HLA-DQB" was the CosMx 1K target HLA-DQB1/2 cut short
    genes = ["IGHG1", "IGHG2", "IGKC", "MALAT1", "HLA-DQA1", "HLA-DQB1/2", "CD83", "CD37", "IL4R", "BST2", "BASP1",
             "IGHD", "CD74", "HLA-DRA", "CXCR5", "CXCL13", "IGHM", "BCL2", "MYC"]
    from PIL import Image
    im3 = Image.open(i3); pad = 90  # white rows below the crop for the longer gene labels
    i3p = Image.new("RGB", (im3.width, im3.height + pad), "white"); i3p.paste(im3.convert("RGB"), (0, 0))
    f = im3.height / (im3.height + pad); i3 = bf.PAN / "v3_F6_3i_bcell_lineage_pad.png"; i3p.save(i3)
    h = overlay("v3_F6_H_bcell_lineage", i3, 112, whites=[(0, .1 * f, .335, .66 * f), (.3, .69 * f, .93, 1)],
                texts=[(.327, y * f, f"{og} {nm[c_]} ({n[og][k]:,})", dict(ha="right", va="center", color=ORGAN_COL[og]))
                       for y, (og, k, c_) in zip(ys, rows)] +
                      [((720 + 58.1 * i) / 2000, .695 * f, gname, dict(ha="right", va="top", rotation=60, fontsize=6.3,
                                                                     rotation_mode="anchor"))
                       for i, gname in enumerate(genes)])
    # r7: scale-bar labels redrawn at 7 pt
    zi = overlay("v3_F6_I_zonation", g, 52, whites=[(.385, .903, .465, .94), (.875, .903, .96, .94)],
                 texts=[(.432, .88, "200 µm", dict(ha="center", va="bottom")), (.916, .88, "200 µm", dict(ha="center", va="bottom"))])
    return {5: ("Gut and lymph-node plasma cells differ in antibody isotype", [
        [P("A", a_organs(a, 40), w=40), P("B", b_umaps(b, 126, 56), w=126)],  # r8: keys redrawn at 6.5 pt
        [P("C", c, w=116), P("D", d_composition(50, 65.7), w=50)],
        # r7: donor-level panels (E, F) before the cell-level isotype panel (G)
        [P("E", f_igg_only(32, 41.5), w=32), P("F", e_pc_donor(52, 41.5), w=52), P("G", e_isotype(80, 41.5), w=80)],
        [P("H", h, w=112, note="preprint 3i"), P("I", zi, w=52, note="preprint 3j")],
    ])}

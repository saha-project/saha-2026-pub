"""Figures S5 (panel size detail) and S5 (RNA-protein detail), v3.

S3 PBMC panels are redrawn from F_pbmc/tables only (the F_pbmc figure PNGs carry labels we may not publish).
"""
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import style as st
import build_figures as bf
from fig3_v3 import save, KAPPA_MIN, WTX, K1, RND

A1 = bf.AN / "E_pros_depth/results/a1"
PB = bf.AN / "F_pbmc/tables"
MF = bf.AN / "H_maxfuse/results"
S3H = 85  # S3 row height, mm (r8, lead: reduce S3 height; per-panel chips dropped, the group headers say it)
COSMX_NAME = {"WTx_all_genes": "WTx, all genes (18,935)", "WTx_HVG2000": "WTx, 2,000 HVGs",
              "UCC1K_subset": "1K panel subset (998)", "random_1K_subset": "random 998-gene subset"}
XEN_NAME = {"X5K_all_4826": "5K, all genes (4,826)", "X5K_HVG2000": "5K, 2,000 HVGs",
            "UCC1K_subset": "1K panel subset (576 on 5K)", "random_576_subset": "random 576-gene subset"}
GS_GENERIC = ["all genes", "2,000 HVGs", "1K panel subset", "random subset, matched size"]
GS_COL = [WTX, "#636363", K1, RND]  # r7: neutral method ladder  # all / HVG / 1K subset / random
PBMC_COL = "#5f6b73"  # neutral slate for PBMC STAMP tags (no organ color)
TAG = {"PROS": ("prostate", st.ORGAN_COL["PROS"]), "PBMC": ("PBMC STAMP", PBMC_COL)}


def header(key, text, w=168, h=4.5):
    """Full-width group header strip: colored rule + label."""
    txt, col = TAG[key]
    fig = st.plt.figure(figsize=(w * st.MM, h * st.MM))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, w); ax.set_ylim(0, h)
    ax.add_patch(st.plt.Rectangle((0, .6), w, h - 1.2, fc=col, ec="none", alpha=.12))
    ax.add_patch(st.plt.Rectangle((0, .6), 1.2, h - 1.2, fc=col, ec="none"))
    ax.text(2.5, h / 2, text, va="center", fontsize=7.5, weight="bold", color=col)
    return save(fig, f"v3_S3_header_{key}")


# ------------------------------------------------------------------ S3
def s3_hist():
    d = pd.read_parquet(A1 / "transcripts_per_cell.parquet", columns=["tx_19k", "tx_1k"])
    fig, ax = st.panel_fig(50, S3H, layout="constrained")
    bins = np.linspace(0, 4.3, 70)
    for k, c, lab in [("tx_19k", WTX, "WTx (18,934 genes)"), ("tx_1k", K1, "1K panel subset")]:
        v = np.log10(d[k].clip(lower=1))
        ax.hist(v, bins=bins, color=c, alpha=.75, lw=0, label=f"{lab}\nmedian {d[k].median():.0f}")
    ax.set_xlabel("transcripts per cell"); ax.set_ylabel("cells (thousands)")
    ax.set_xticks([0, 1, 2, 3, 4]); ax.set_xticklabels(["1", "10", "100", "1,000", "10,000"])
    ax.yaxis.set_major_formatter(lambda y, _: f"{y / 1e3:.0f}")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.55)  # 2026-11-22: headroom so the legend clears the 1K histogram
    ax.legend(loc="upper left", fontsize=6, borderaxespad=0)
    ax.set_title(f"1K subset: {d.tx_19k.median() / d.tx_1k.median():.0f}× fewer transcripts\n({len(d):,} cells)",
                 fontsize=7, loc="left")
    return save(fig, "v3_S3_A_tx_hist")


def s3_state_f1():
    d = pd.read_csv(A1 / "oracle_per_state.csv")
    d = d[d.resolution == 2.0]
    w = d.assign(grp=d.panel.where(~d.panel.str.startswith("rand"), "rand")).groupby(["label", "grp"]).f1.mean().unstack()
    fig, ax = st.panel_fig(50, S3H, layout="constrained")
    ax.scatter(w["19K_seed1"], w["rand"], s=8, color=RND, lw=0, label="random 1K (mean of 3)")
    ax.scatter(w["19K_seed1"], w["UCC1K"], s=10, color=K1, lw=0, label="1K panel subset")
    ax.plot([0, 1], [0, 1], ":", color="0.4", lw=.7)
    ax.set_xlim(-.03, 1.03); ax.set_ylim(-.03, 1.03)
    ax.set_xlabel("state F1, WTx re-seed"); ax.set_ylabel("state F1, 1K gene set")
    nab = int((w["UCC1K"] > w["rand"]).sum())
    print(f"  S3B states with 1K F1 > random-1K mean F1: {nab} of {len(w)}")
    ax.set_title(f"State F1 on 1K genes vs WTx,\nrandom 1K as baseline\n(1K above random: {nab} of {len(w)})",
                 fontsize=7, loc="left")
    ax.legend(loc="upper left", fontsize=6, borderaxespad=0, handletextpad=.2)
    return save(fig, "v3_S3_B_state_f1")


def s3_type_f1():
    d = pd.read_csv(A1 / "oracle_per_type.csv")
    d = d[d.resolution == 1.0]
    d = d.assign(grp=d.panel.where(~d.panel.str.startswith("rand"), "rand")).groupby(["label", "grp"]).f1.mean().unstack()
    d = d.sort_values("19K_seed1")
    fig, ax = st.panel_fig(64, S3H, layout="constrained")
    y = np.arange(len(d))
    for off, k, c, lab in [(.27, "19K_seed1", WTX, "WTx re-seed"), (0, "UCC1K", K1, "1K subset"),
                           (-.27, "rand", RND, "random 1K")]:
        ax.barh(y + off, d[k], .27, color=c, label=lab)
    ax.set_yticks(y); ax.set_yticklabels(d.index, fontsize=6.5)
    for i in np.where((d == 0).all(1))[0]:  # r8: basal epithelial is a true 0 (no Leiden cluster has a basal majority
        ax.text(.02, y[i], "F1 = 0, all gene sets", va="center", fontsize=6.5, color="0.35")  # in any gene set at res 1)
    ax.axvline(.5, color="0.5", ls="--", lw=.6)
    ax.set_xlabel("type F1 (resolution 1)"); ax.set_xlim(0, 1)
    ok = (d >= .5).sum()
    ax.set_title(f"1K panel recovers {ok['UCC1K']} of {len(d)} types;\nrandom 1K, {ok['rand']}", fontsize=7, loc="right")
    fig.legend(loc="outside lower center", ncol=3, fontsize=6.5, handlelength=1, handletextpad=.3, columnspacing=.6)
    return save(fig, "v3_S3_C_type_f1")


def s3_pbmc_ari():
    c = pd.read_csv(PB / "cosmx_resolution_ari.csv")
    x = pd.read_csv(PB / "xenium_resolution_ari.csv")
    x = x[x.label_level == "l2"]
    fig, axs = st.panel_fig(104, S3H, ncols=2, layout="constrained")
    for ax, d, names, ttl in [(axs[0], c, COSMX_NAME, "PBMC, CosMx WTx\n(vs HieraType labels)"),
                              (axs[1], x, XEN_NAME, "PBMC, Xenium 5K\n(vs Azimuth level-2 labels)")]:
        ref = d[d.panel == list(names)[0]].set_index("resolution").ARI  # all genes = 1 (v7: no cross-platform ARI)
        for k, lab, col, mk, ls in zip(names, GS_GENERIC, GS_COL, "osD^", ["-", "--", "-.", ":"]):  # r7b: marker + dash per gene set
            g = d[d.panel == k].sort_values("resolution")
            ax.plot(g.resolution, g.ARI.values / ref.reindex(g.resolution).values, ls=ls, marker=mk, color=col, ms=3.5,
                    label=lab, lw=1.1, mec="k", mew=.4)
        ax.axhline(1, color="0.85", lw=.5)
        ax.set_xticks([.5, 1, 2]); ax.set_xticklabels(["0.5", "1", "2"])
        ax.set_xlabel("Leiden resolution"); ax.set_title(ttl, fontsize=7)
        ax.set_ylim(0, 2.3)
    axs[0].set_ylabel("ARI relative to all genes")
    fig.suptitle("Gene subsets vs all genes, per platform", fontsize=7)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=6.5, handlelength=2.4,
               columnspacing=1)  # r8: one key below both panels (gene counts per platform in the legend text)
    return save(fig, "v3_S3_D_pbmc_ari")


def s3_pbmc_types():
    d = pd.read_csv(PB / "xenium_resolution_types.csv")
    d = d[(d.resolution == 0.5) & (d.n_cells_label >= 100)]
    w = d.pivot_table(index="label", columns="panel", values="best_F1")
    n = d.groupby("label").n_cells_label.first()
    fig, ax = st.panel_fig(60, S3H, layout="constrained")
    ax.scatter(w["X5K_all_4826"], w["UCC1K_subset"], s=np.clip(np.sqrt(n[w.index]) / 2.5, 3, 40), color=K1, lw=0)
    ax.plot([0, 1], [0, 1], ":", color="0.4", lw=.7)
    for lab in ["pDC", "cDC2", "Treg", "CD14 Mono", "NK"]:
        if lab in w.index:
            ax.annotate(lab, (w.loc[lab, "X5K_all_4826"], w.loc[lab, "UCC1K_subset"]),
                        xytext=(3, -1), textcoords="offset points", fontsize=6)
    # 2026-11-22: CD56bright NK sits in the low-F1 cluster; its label goes below the cluster with a leader line
    ax.annotate("CD56$^{bright}$ NK", (w.loc["NK_CD56bright", "X5K_all_4826"], w.loc["NK_CD56bright", "UCC1K_subset"]),
                xytext=(.09, -.085), fontsize=6, va="center", arrowprops=dict(arrowstyle="-", lw=.5, color="0.3", shrinkB=2))
    ax.set_xlim(-.02, 1); ax.set_ylim(-.13, 1); ax.set_yticks([0, .2, .4, .6, .8, 1])
    ax.set_xlabel("best F1, 5K all genes"); ax.set_ylabel("best F1, 1K panel subset")
    ax.set_title("Most PBMC types keep F1 on 1K genes\n(types ≥ 100 cells, resolution 0.5)", fontsize=7, loc="left")
    return save(fig, "v3_S3_E_pbmc_types")


# ------------------------------------------------------------------ S5
def s5_m3(w=44, h=68):
    m = pd.read_csv(MF / "M3_per_marker_rho.csv")
    orgs = m.groupby("organ").rho.median().sort_values().index.tolist()
    fig, ax = st.panel_fig(w, h, layout="constrained")
    for i, o in enumerate(orgs):
        v = m[m.organ == o].rho.dropna()
        ax.scatter(v, i + np.random.default_rng(i).uniform(-.25, .25, len(v)), s=4, lw=0, alpha=.7,
                   color=st.ORGAN_COL[o])
        ax.plot([v.median()] * 2, [i - .35, i + .35], color="k", lw=1.4)
    ax.axvline(0, color="0.6", lw=.5)
    ax.axvline(m.rho.median(), color=st.ACCENT, lw=.7, ls="--")
    ax.set_title(f"Per-marker protein–RNA ρ per organ\n(pooled median {m.rho.median():.2f}, dashed)", fontsize=7, loc="left")
    ax.set_yticks(range(len(orgs))); ax.set_yticklabels(orgs)
    ax.set_xlabel("per-marker ρ across lineages\n(57 protein–gene pairs)"); ax.set_xlim(-1.05, 1.05)
    return save(fig, "v3_S5_B_m3_rho")


def s5_confusion(w=166, h=86):
    c = pd.read_csv(MF / "M1_confusion_scimap_rows_vs_maxfuse_cols.csv")
    k = pd.read_csv(MF / "M1_maxfuse_label_agreement.csv")
    k = k[k.level == "7-lineage"].set_index("organ").kappa
    lins = ["Epithelial", "Endothelial", "Stromal", "T", "B", "Myeloid", "Immune-other"]
    short = ["epi", "endo", "strom", "T", "B", "myel", "imm-o"]
    orgs = [o for o in st.ORGANS if o in set(c.organ)]
    # r10: one row of 9 tiles; lineage names on the first tile only (rows and columns share one order)
    # manual mm layout (constrained layout wasted ~25% of the width): 10 mm y labels, 9 mm colour bar, 1.4 mm gaps
    fig = plt.figure(figsize=(w * st.MM, h * st.MM))
    L, CB, G = 11.5, 8.0, 1.2
    t = (w - L - CB - G * 8) / 9
    y0 = 9.5  # x tick labels + axis label below the tiles (mm)
    axs = [fig.add_axes([(L + i * (t + G)) / w, y0 / h, t / w, t / h]) for i in range(9)]
    for i, (ax, o) in enumerate(zip(axs, orgs)):
        m = c[c.organ == o].set_index("lin_p")[lins].reindex(lins).fillna(0).values
        m = m / m.sum(1, keepdims=True)  # row = protein label, fraction by matched-RNA label
        am = m.argmax(1)
        dg, cols = int((am == np.arange(7)).sum()), sorted(set(am))
        print(f"  S5C {o}: kappa {k[o]:.2f}; {dg}/7 protein rows peak on their own RNA label; row peaks -> "
              f"{[lins[i] for i in cols]}")
        im = ax.imshow(m, cmap="Greys", vmin=0, vmax=1, zorder=1)  # r9: no fading for kappa < KAPPA_MIN (lead)
        ax.set_title(f"{o}\nκ {k[o]:.2f}", fontsize=7, linespacing=1.1)
        ax.set_xticks(range(7)); ax.set_xticklabels(short if i == 0 else [], rotation=90, fontsize=6.5)
        ax.set_yticks(range(7)); ax.set_yticklabels(short if i == 0 else [], fontsize=6.5)
        ax.tick_params(length=1.5, pad=1)
        if i == 0:
            ax.set_ylabel("protein label", fontsize=7)
    cb = fig.colorbar(im, cax=fig.add_axes([(w - CB + 0.8) / w, y0 / h, 1.4 / w, t / h]), ticks=[0, .5, 1])
    cb.ax.set_title("row\nfrac.", fontsize=6.5, loc="left", pad=6, linespacing=1); cb.ax.tick_params(labelsize=6.5, length=1.5)
    fig.text((L + t + G) / w, 1.0 / h, "columns: label of the MaxFuse-matched RNA cell (same order as rows)",
             ha="left", va="bottom", fontsize=7)
    fig.text(0, 1, "Cell-level label agreement per organ; diagonal in APE, ILE, COL, PROS", ha="left", va="top", fontsize=7)
    return save(fig, "v3_S5_C_confusion")


def _big(fn, *a):
    """r12 (lead): S5 rows A-C and E-G get +0.5 pt on every text (ticks 7, labels/titles 7.5) at save time, so the
    shared panel code (fig4_v3, also Figure 3F) is untouched."""
    import fig4_v3 as F4
    import fig3_v3 as F3
    from matplotlib.text import Text

    def save_big(fig, name):
        for t in fig.findobj(Text):
            if t.get_text():
                t.set_fontsize(t.get_fontsize() + .5)
        return F3.save(fig, name)
    g = globals()
    old = F4.save, g["save"]
    F4.save = g["save"] = save_big
    try:
        return fn(*a)
    finally:
        F4.save, g["save"] = old


def spec():
    import fig4_v3 as F4  # late import: fig4_v3 imports fig3_v3
    R = "REDRAWN"
    s3 = ("Panel size: 1K subset of whole-transcriptome data, prostate and PBMC STAMP", [
        [bf.P("", header("PROS", "Whole-transcriptome prostate sections, CosMx WTx (A–C)"), w=168)],
        [bf.P("A", s3_hist(), w=50, status=R), bf.P("B", s3_state_f1(), w=50, status=R),
         bf.P("C", s3_type_f1(), w=64, status=R)],
        [bf.P("", header("PBMC", "PBMC STAMP, CosMx WTx and Xenium 5K (D–E)"), w=168)],
        [bf.P("D", s3_pbmc_ari(), w=104, status=R, note="F_pbmc tables"),
         bf.P("E", s3_pbmc_types(), w=60, status=R, note="F_pbmc tables")],
    ])
    t = F4.kappa_table()
    h = 76  # 2026-11-23b: back to 76 mm to fill the page (r12 had 64)
    # r9: old B (kappa bars + bootstrap CI) dropped: CIs are +/-0.004 at most (invisible) and the kappas are in the
    # D titles; CI values go in the legend. Old E moved up into row 1; old F-H on one row. Re-lettered A-G.
    s5 = ("RNA–protein detail: per-organ concordance, label agreement and same-section matching in prostate", [
        [bf.P("A", s5_confusion(166, 37), w=166, status=R, note="H_maxfuse M1")],  # first cited in text
        [bf.P("B", _big(s5_m3, 54, h), w=54, status=R, note="H_maxfuse M3"),
         bf.P("C", _big(F4.f_transcripts, t, 48, h), w=48, status=R, note="H_maxfuse M1"),
         bf.P("D", _big(F4.a_tolerance, 62, h), w=62, status=R, note="E_pros_depth a3")],
        [bf.P("E", _big(F4.b_neighbor, 54, h), w=54, status=R, note="E_pros_depth a3"),
         bf.P("F", _big(F4.c_celltype, 52, h), w=52, status=R, note="E_pros_depth a3"),
         bf.P("G", _big(F4.s5_detection, 58, h), w=58, status=R, note="E_pros_depth a3")],
    ])
    return {"S5": s3, "S6": s5}

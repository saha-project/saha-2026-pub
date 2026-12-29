"""Old Figure 4 (v3) RNA-protein concordance panels. v4: no main figure of its own.
f_genes (kappa vs genes/cell) is Figure 3F (r7); the other panels are Figure S6 B, C, E-H (supp3_v3; v7 audit layout).
All panels redrawn from tables at slot size; A2/A3 colors = style.SLIDE_COL. Explanatory text and test details: legends/Fig3.md (3F) and the S5 legend."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon, mannwhitneyu, false_discovery_control
import build_figures as bf
import style as st
from fig3_v3 import save, ptxt, KAPPA_MIN
from matplotlib.lines import Line2D

A3 = bf.AN / "E_pros_depth/results/a3"
MF = bf.AN / "H_maxfuse"
SC = st.SLIDE_COL
H = 43  # row height, mm (v4: these panels are Figure S6 D-H; v6: 43 so the larger S5A fits)


def a_tolerance(w=50, h=H):
    d = pd.read_csv(A3 / "match_rate_vs_tolerance.csv")
    d = d[d.offset_corrected]
    fig, ax = st.panel_fig(w, h, layout="constrained")
    for sl, g in d.groupby("slide"):
        ax.plot(g.tol_um, g.frac_rna_matched, "-o", color=SC[sl], ms=2.5, label=f"{sl} matched")
        ax.plot(g.tol_um, g.chance_frac_rna, ":", color=SC[sl], lw=1.2, label=f"{sl} chance")
    ax.axvline(3, color="0.6", lw=.6, ls="--")
    ax.text(3.15, .96, "3 µm", fontsize=6.5, color="0.4")
    ax.set_xlabel("match tolerance (µm)"); ax.set_ylabel("fraction of RNA cells matched")
    ax.set_ylim(0, 1); ax.set_xticks([0, 2, 4, 6, 8])
    ax.legend(loc="lower right", fontsize=6, handlelength=1.4, borderaxespad=0)  # one column: clears the chance curves
    at3 = d[d.tol_um == 3]
    ax.set_title(f"At 3 µm, {at3.frac_rna_matched.min():.0%}–{at3.frac_rna_matched.max():.0%} of cells match\n"
                 f"(chance {at3.chance_frac_rna.min():.0%}–{at3.chance_frac_rna.max():.0%})", fontsize=7, loc="left")
    return save(fig, "v3_F4_A_tolerance")


def b_neighbor(w=60, h=H):
    m = pd.read_csv(A3 / "per_marker_rho.csv")
    fig, ax = st.panel_fig(w, h, layout="constrained")
    for sl, g in m.groupby("slide"):
        ax.scatter(g.rho_neighbour_8_20um, g.rho_matched_cell, s=7, color=SC[sl], lw=0, label=sl, alpha=.85)
    lim = (-.02, .36)
    ax.plot(lim, lim, color="0.5", lw=.6, ls="--"); ax.set_xlim(lim); ax.set_ylim(lim)
    top = m.groupby("gene")[["rho_neighbour_8_20um", "rho_matched_cell"]].mean().nlargest(3, "rho_matched_cell")
    off = {"VIM": (4, 1, "left"), "HLA-DRA": (-3, 5, "right")}  # VIM and HLA-DRA sit 0.04 apart: split them
    for gname, r in top.iterrows():
        dx, dy, ha = off.get(gname, (4, -2, "left"))
        ax.annotate(gname, (r.rho_neighbour_8_20um, r.rho_matched_cell), xytext=(dx, dy), textcoords="offset points",
                    fontsize=6.5, style="italic", ha=ha, va="center")
    sl_ = sorted(m.slide.unique())
    ps = [wilcoxon(m[m.slide == s].rho_matched_cell, m[m.slide == s].rho_neighbour_8_20um).pvalue for s in sl_]
    q = false_discovery_control(ps)
    for s, p_, q_ in zip(sl_, ps, q):
        print(f"  S5E {s}: matched vs neighbor rho, paired Wilcoxon n = {(m.slide == s).sum()} markers, P = {p_:.2g}, q = {q_:.2g}")
    frac = (m.rho_matched_cell > m.rho_neighbour_8_20um).mean()
    ax.text(.97, .04, f"matched > neighbor: {frac:.0%}\n" + ", ".join(f"{s} {ptxt(q_)}" for s, q_ in zip(sl_, q)),
            transform=ax.transAxes, ha="right", fontsize=6.5)
    ax.set_xlabel("ρ with neighbor 8–20 µm away"); ax.set_ylabel("ρ with matched cell (≤ 3 µm)")
    ax.set_title(f"Matched cell beats neighbor\nfor {frac:.0%} of markers", fontsize=7, loc="left")
    ax.legend(loc="upper left", fontsize=6.5, borderaxespad=0, handletextpad=.2)
    return save(fig, "v3_F4_B_matched_vs_neighbour")


def c_celltype(w=54, h=H):
    c = pd.read_csv(A3 / "per_marker_celltype_rho.csv")
    fig, ax = st.panel_fig(w, h, layout="constrained")
    cols = [("rho_celltype_matched", "matched cells,\n10 RNA types"), ("rho_celltype_unmatched_celesta", "unmatched,\n5 protein types")]
    for i, (k, _) in enumerate(cols):
        v = c[k].dropna()
        ax.boxplot([v], positions=[i], widths=.5, showfliers=False, medianprops={"color": "k", "lw": 1.2},
                   boxprops={"lw": .6}, whiskerprops={"lw": .6}, capprops={"lw": .6})
        for j, (sl, g) in enumerate(c.groupby("slide")):
            y = g[k].dropna()
            x = i + (j - .5) * .22 + np.random.default_rng(i * 2 + j).uniform(-.07, .07, len(y))
            ax.scatter(x, y, s=4, color=SC[sl], lw=0, alpha=.8, label=sl if i == 0 else None, zorder=3)
    ax.axhline(0, color="0.6", lw=.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels([l for _, l in cols])
    ax.set_ylabel("cell-type-level ρ per marker"); ax.set_ylim(-1.05, 1.3); ax.set_yticks([-1, -.5, 0, .5, 1])
    sl_ = sorted(c.slide.unique())
    ps = [wilcoxon(g.rho_celltype_matched, g.rho_celltype_unmatched_celesta).pvalue for _, g in c.groupby("slide")]
    q = false_discovery_control(ps)
    for s, p_, q_ in zip(sl_, ps, q):
        print(f"  S5F {s}: matched vs unmatched cell-type rho, paired-by-marker Wilcoxon n = {(c.slide == s).sum()}, "
              f"P = {p_:.2g}, q = {q_:.2g}")
    ax.set_title("Matched, unmatched labels\ngive the same cell-type ρ", fontsize=7, loc="left")
    ax.text(.5, .99, "paired by marker: " + ", ".join(f"{s} q = {q_:.2f}" for s, q_ in zip(sl_, q)), transform=ax.transAxes,
            ha="center", va="top", fontsize=6.5)
    ax.legend(loc="lower left", fontsize=6.5, borderaxespad=0, handletextpad=.2, ncol=2, columnspacing=.6)
    return save(fig, "v3_F4_C_celltype_rho")


def detection_ax(ax, compact=False):
    """bf.f4cd_rna_protein logic (detection >= 10% split), restyled. Returns (low, high) medians."""
    c = pd.read_csv(A3 / "per_marker_celltype_rho.csv")
    m = pd.read_csv(A3 / "per_marker_rho.csv")
    d = c.merge(m, on=["slide", "protein", "gene"])
    for sl, g in d.groupby("slide"):
        ax.scatter(g.rna_detect_frac * 100, g.rho_celltype_matched, s=5 if compact else 7, color=SC[sl], label=sl,
                   lw=0, alpha=.85)
    ax.set_xscale("log"); ax.axvline(10, color="0.6", ls="--", lw=.6)
    hi, lo = d[d.rna_detect_frac >= .1], d[d.rna_detect_frac < .1]
    if not compact:
        off = {"ACTA2": (-8, 5), "VIM": (-12, -1), "HLA-DRA": (-9, -8)}  # fan the three top genes out to the left
        for gname in hi.groupby("gene").rho_celltype_matched.max().nlargest(4).index:
            r = hi[hi.gene == gname].sort_values("rho_celltype_matched").iloc[-1]
            ax.annotate(gname, (r.rna_detect_frac * 100, r.rho_celltype_matched), xytext=off.get(gname, (-3, 2)),
                        textcoords="offset points", fontsize=6, style="italic", ha="right", va="center",
                        arrowprops=dict(arrowstyle="-", lw=.4, color="0.4", shrinkA=0, shrinkB=1) if gname in off else None)
    ax.set_xticks([1, 3, 10, 30]); ax.set_xticklabels(["1", "3", "10", "30"]); ax.minorticks_off()
    ax.set_xlabel("RNA detected (% of cells)"); ax.set_ylabel("cell-type-level ρ (matched)")
    ax.set_ylim(-1.05, 1.15)
    return lo, hi


def kappa_table():
    k = pd.read_csv(MF / "results/M1_maxfuse_label_agreement.csv")
    k7 = k[k.level == "7-lineage"].set_index("organ").kappa
    k4 = k[k.level == "4-compartment"].set_index("organ").kappa
    o = pd.read_parquet(MF / "out/rna_obs_extra.parquet", columns=["SAHA_organcode", "nCount_RNA", "nFeature_RNA"])
    med = o.groupby("SAHA_organcode")[["nCount_RNA", "nFeature_RNA"]].median()
    return pd.DataFrame({"k7": k7, "k4": k4}).join(med)


def kappa_boot(n_boot=1000, seed=0):
    """95% CI of the 7-lineage kappa per organ: multinomial bootstrap of the M1 confusion matrix (unit = cell;
    1 section per organ, so this is measurement precision, not donor-level variation). No kappa permutation table exists."""
    c = pd.read_csv(MF / "results/M1_confusion_scimap_rows_vs_maxfuse_cols.csv")
    lins = ["Epithelial", "Endothelial", "Stromal", "T", "B", "Myeloid", "Immune-other"]
    rng = np.random.default_rng(seed)

    def kap(m):
        n = m.sum(); pe = (m.sum(0) * m.sum(1)).sum() / n ** 2
        return (np.trace(m) / n - pe) / (1 - pe)
    out = {}
    for o, g in c.groupby("organ"):
        m = g.set_index("lin_p")[lins].reindex(lins).fillna(0).values
        n = int(m.sum())
        b = [kap(rng.multinomial(n, (m / n).ravel()).reshape(7, 7)) for _ in range(n_boot)]
        out[o] = (kap(m), *np.percentile(b, [2.5, 97.5]), n)
    return pd.DataFrame(out, index=["k", "lo", "hi", "n"]).T


def e_maxfuse(t, w=50, h=H):
    """S5: 7-lineage kappa per organ with 95% bootstrap CI (v7 audit: the tile-null half is removed)."""
    o = t.k7.sort_values(ascending=False).index.tolist()
    kb = kappa_boot()
    for g in o:
        print(f"  S5 kappa {g}: {kb.loc[g, 'k']:.3f} [{kb.loc[g, 'lo']:.3f}, {kb.loc[g, 'hi']:.3f}] (bootstrap, {int(kb.loc[g, 'n'])} cells)")
    fig, a = st.panel_fig(w, h, layout="constrained")
    x = np.arange(len(o))
    a.bar(x, t.loc[o, "k7"], color=[st.ORGAN_COL[g] if t.loc[g, "k7"] >= KAPPA_MIN else "0.8" for g in o], width=.7, label="7 lineages")
    a.errorbar(x, kb.loc[o, "k"], yerr=[kb.loc[o, "k"] - kb.loc[o, "lo"], kb.loc[o, "hi"] - kb.loc[o, "k"]],
               fmt="none", ecolor="k", elinewidth=.6, capsize=1.2)
    a.scatter(x, t.loc[o, "k4"], color="k", s=6, zorder=3, label="4 compartments")
    a.axhline(0, color="0.5", lw=.5)
    a.set_ylabel("Cohen's κ, protein vs\nmatched-RNA lineage"); a.set_ylim(-.05, .95)
    a.legend(loc="upper right", fontsize=6.5, borderaxespad=0, handletextpad=.3, handlelength=1)
    a.set_title("κ per organ, 95% bootstrap CI", fontsize=7, loc="left")
    a.set_xticks(x); a.set_xticklabels(o, rotation=90, fontsize=6.5)
    return save(fig, "v3_F4_E_maxfuse")


OFF = {"BM": (4, -6, "left"), "LN": (0, 7, "center"), "LIV": (3, 3, "left"), "APE": (-3, 3, "right"),
       "ILE": (3, 4, "left"), "COL": (3, -3, "left"), "PROS": (-3, 5, "right")}  # label nudges


def kappa_ax(ax, t, col, lab):
    for g, r in t.iterrows():
        ok = r.k7 >= KAPPA_MIN
        ax.scatter(r[col], r.k7, s=12, color=st.ORGAN_COL[g] if ok else "white",
                   edgecolor=st.ORGAN_COL[g], lw=.8, zorder=3)
        dx, dy, ha = OFF.get(g, (3, 0, "left"))
        ax.annotate(g, (r[col], r.k7), xytext=(dx, dy), textcoords="offset points", fontsize=6.5,
                    color=st.ORGAN_COL[g], ha=ha, va="center")
    rho, p = spearmanr(t[col], t.k7)
    print(f"  kappa vs {col}: Spearman rho = {rho:.3f}, P = {p:.2g}, n = {len(t)} organs")
    ax.set_xscale("log"); ax.set_xlabel(lab, labelpad=1)
    ax.text(.03, .97, f"ρ = {rho:.2f}, P = {p:.2g}", transform=ax.transAxes, va="top", fontsize=6.5)
    ax.set_ylim(-.2, .75); ax.set_yticks([0, .25, .5])  # room for BM below the tick labels
    ax.minorticks_off()
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.5, mfc=c, mec="0.3", mew=.8, label=l)
                       for c, l in [("0.3", f"κ ≥ {KAPPA_MIN}"), ("white", f"κ < {KAPPA_MIN}")]],
              loc="lower right", fontsize=6.5, handletextpad=.1, borderaxespad=.2, labelspacing=.2)
    if col == "nCount_RNA":
        ax.set_xticks([50, 100, 200, 400]); ax.set_xticklabels(["50", "100", "200", "400"])
    else:
        ax.set_xticks([40, 80, 160]); ax.set_xticklabels(["40", "80", "160"])


def f_transcripts(t, w=44, h=48):
    """S5: kappa vs median transcripts per cell (the old 4F upper half)."""
    fig, ax = st.panel_fig(w, h, layout="constrained")
    kappa_ax(ax, t, "nCount_RNA", "median transcripts / cell")
    ax.set_ylabel("κ (7 lineages)")
    ax.set_title("κ also rises with\ntranscripts per cell", fontsize=7, loc="left")  # ρ, P printed in the panel by kappa_ax
    return save(fig, "v3_S5_kappa_vs_transcripts")


def f_genes(t, w=70, h=56):
    """Figure 3F (r7; 2F in v4): kappa vs median genes per cell only. rho vs RNA detection moved to Figure S6 (s5_detection)."""
    fig, b = st.panel_fig(w, h, layout="constrained")
    kappa_ax(b, t, "nFeature_RNA", "median genes / cell")
    b.set_ylabel("κ (7 lineages)", labelpad=1)
    b.set_title(f"Label agreement across organs vs\ngenes detected per RNA cell (n = {len(t)})", fontsize=7, loc="left")
    return save(fig, "v3_F2_F_concordance_vs_detection")


def s5_detection(w=80, h=50):
    """S5 (was v4 Figure 2F left): per-marker cell-type-level rho vs RNA detection, prostate depth tier."""
    fig, a = st.panel_fig(w, h, layout="constrained")
    lo, hi = detection_ax(a)
    mw = mannwhitneyu(lo.rho_celltype_matched, hi.rho_celltype_matched)
    print(f"  S5 rho < 10% vs >= 10% detection: Mann-Whitney U = {mw.statistic:.1f}, n = {len(lo)} vs {len(hi)} "
          f"marker x slide, medians {lo.rho_celltype_matched.median():.2f} vs {hi.rho_celltype_matched.median():.2f}, P = {mw.pvalue:.2g}")
    g = pd.concat([pd.read_csv(A3 / "per_marker_celltype_rho.csv").merge(pd.read_csv(A3 / "per_marker_rho.csv"), on=["slide", "protein", "gene"])]).groupby("gene")[["rho_celltype_matched", "rna_detect_frac"]].mean()
    gl, gh = g[g.rna_detect_frac < .1].rho_celltype_matched, g[g.rna_detect_frac >= .1].rho_celltype_matched
    gp = mannwhitneyu(gl, gh).pvalue
    a.set_title(f"Per-gene ρ vs RNA detection\n(prostate): median {gl.median():.2f} below\nvs {gh.median():.2f} above 10%\n(per gene, n = {len(gl)} vs {len(gh)}; P = {gp:.2f})", fontsize=7, loc="left")
    a.legend(loc="lower left", fontsize=6.5, borderaxespad=0, handletextpad=.1)
    return save(fig, "v3_S5_rho_vs_detection")


def spec():
    return {}  # content now in Figure 3F (f_genes) and Figure S6 (supp3_v3.spec)

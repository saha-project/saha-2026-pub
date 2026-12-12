"""Figure S9 (r13): cross-platform spatial replication detail. Source: D_platform/spatial_replicability
(REPORT.md; rep_P*_per_block.csv, rep_P*_cell_counts.csv, stats/P1_moran.csv, niche_matched_centroids_P*.csv).
r13: the IFN-γ / MMP9 / crypt-niche / field panels are withdrawn; r14: A/B = former Figure 6E/F (old module in _work/backup_v13/fig6_tech/).
The label-quality panel (B_ibd/disease_replication/label_quality.csv) is not drawn: on the same blocks it separates
the datasets by platform, so it would read as a platform ranking."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr
import style as S
import build_figures as bf
from fig7_v3 import SR, heat_pair, pfmt, panel_coloc, panel_niche

GREY_P1, GREY_P2 = "k", "0.55"


def save(fig, name):
    p = bf.PAN / f"v3_S6_{name}.png"
    fig.savefig(p, dpi=450)
    plt.close(fig)
    return p


def per_block(pair):
    d = pd.read_csv(SR / f"rep_{pair}_per_block.csv")
    d = d[d.comparison == "between-platform"].copy()
    d["ratio"] = d.block.map(pd.read_csv(SR / f"rep_{pair}_cell_counts.csv").set_index("block").ratio)
    return d


P1_COLS = [("comp_r", "composition r"), ("nh_r_z", "co-localization r"), ("nh_sign_agree", "same sign"),
           ("mo_det_r_I", "Moran's I r"), ("mo_det_top10_overlap", "top-decile overlap"),
           ("nicheM_r", "niche-proportion r")]


def p1_table(w=74, h=66, title="Independent IBD cohort, CosMx 6K vs Xenium 5K, per block"):
    d = per_block("P1").set_index("block").loc[["I0387", "I0400", "I0355", "I0380"]]
    M = d[[c for c, _ in P1_COLS]].values.astype(float)
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))
    fig.text(0, (h - .4) / h, title, fontsize=7, weight="bold", va="top")
    x0, top, bot = 21, 6.5, 24
    a = fig.add_axes([x0 / w, bot / h, (w - x0 - 1) / w, (h - top - bot) / h])
    a.imshow(M, cmap=S.DIV_CMAP, vmin=-1, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            a.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                   color="w" if abs(M[i, j]) > .6 else "k")
    a.set_xticks(range(len(P1_COLS)), [l for _, l in P1_COLS], rotation=45, ha="right", rotation_mode="anchor")
    a.set_yticks(range(len(d)), [f"{b}\n({int(d.loc[b, 'ratio'] * 10) / 10:g}× cells)" if d.loc[b, "partial_section"]
                                 else b for b in d.index], linespacing=1.0)
    a.get_yticklabels()[-1].set_color("0.45")
    a.tick_params(length=0, pad=1.5)
    for sp in a.spines.values():
        sp.set_visible(False)
    a.axhline(2.5, color="w", lw=2)
    return save(fig, "A_p1_table"), d[[c for c, _ in P1_COLS]].round(2)


def p2_tracks(w=92, h=66, title="Independent IBD cohort, CosMx 1K vs Xenium 377: agreement tracks composition agreement", ratio=True):
    d = per_block("P2")
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))
    fig.text(0, (h - .4) / h, title, fontsize=7, weight="bold", va="top", linespacing=1.1)
    top, bot, gap = (7.5 if ratio else 10.5), 9.5, 12
    sq, sh = ((w - 9 - gap - 2) / 2 if ratio else w - 11), h - top - bot
    out = {}
    for k, (x, xl, logx) in enumerate([("comp_r", "composition r", False), ("ratio", "cell-count ratio (larger / smaller)", True)][:2 if ratio else 1]):
        a = fig.add_axes([(9 + k * (sq + gap)) / w, bot / h, sq / w, sh / h])
        part = d.partial_section.values
        a.scatter(d[x][~part], d.nh_r_z[~part], s=14, color="0.35", lw=.3, edgecolor="w", zorder=3)
        a.scatter(d[x][part], d.nh_r_z[part], s=14, facecolor="none", edgecolor="0.35", lw=.7, zorder=3)
        rho, p = spearmanr(d[x], d.nh_r_z)
        out[x] = (rho, p)
        a.text(*((.04, .97, f"ρ = {rho:.2f}\nP = {pfmt(p)}\nn = {len(d)} blocks") if k == 0 else
                 (.97, .03, f"ρ = {rho:.2f}\nP = {pfmt(p)}\nn = {len(d)} blocks")), transform=a.transAxes,
               va="top" if k == 0 else "bottom", ha="left" if k == 0 else "right", fontsize=6.5, linespacing=1.15)
        if logx:
            a.set_xscale("log"); a.axvline(3, color="0.6", lw=.6, ls="--")
            a.set_xticks([1, 3, 10], ["1", "3", "10"])
            a.text(3.2, .97, "> 3×: open", fontsize=6.5, color="0.4", va="top", transform=a.get_xaxis_transform())
        a.set_ylim(0, 1); a.set_xlabel(xl, labelpad=1)
        a.set_ylabel("co-localization r" if k == 0 else "", labelpad=1)
    nr, npv = spearmanr(d.comp_r, d.nicheM_r)
    out["niche_vs_comp"] = (nr, npv)
    return save(fig, "B_p2_tracks"), out


def moran(w=58, h=66, block="I0400", title="Same genes lead on both platforms"):
    m = pd.read_csv(SR / "stats/P1_moran.csv")
    m = m[m.block == block].pivot_table(index="gene", columns="platform", values=["moran_I", "frac_detected"])
    m = m[(m["frac_detected"] >= .02).all(1)]["moran_I"]
    a_, b_ = m["CosMx 6K"].values, m["Xenium 5K"].values
    r = pearsonr(a_, b_)[0]
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))
    fig.text(0, (h - .4) / h, title, fontsize=7, weight="bold", va="top")
    ax = fig.add_axes([11 / w, 9.5 / h, (w - 13) / w, (h - 9.5 - 6.5) / h])
    ax.scatter(a_, b_, s=3, color="0.5", lw=0, rasterized=True)
    rk = (m.rank(ascending=False)).mean(1).sort_values()
    lead = rk.index[:6]
    ax.scatter(m.loc[lead, "CosMx 6K"], m.loc[lead, "Xenium 5K"], s=8, color="k", lw=0, zorder=3)
    for g in lead:
        right = m.loc[g, "CosMx 6K"] > .1
        ax.annotate(g, (m.loc[g, "CosMx 6K"], m.loc[g, "Xenium 5K"]), (-3 if right else 3, -1), textcoords="offset points",
                    fontsize=6.5, style="italic", va="center", ha="right" if right else "left")
    ax.set_xlabel("CosMx 6K Moran's I", labelpad=1, color=S.PLATFORM_COL["CosMx 6K"])
    ax.set_ylabel("Xenium 5K Moran's I", labelpad=1, color=S.PLATFORM_COL["Xenium 5K"])
    ax.text(.04, .97, f"block {block}\nr = {r:.2f}, n = {len(m):,} genes", transform=ax.transAxes, va="top", fontsize=6.5)
    return save(fig, "C_moran"), dict(r=r, n=len(m), lead=list(lead))


def niche_prop(w=52, h=66, title="Niche proportions\nfollow composition"):
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))
    fig.text(0, (h - .4) / h, title, fontsize=7, weight="bold", va="top", linespacing=1.1)
    ax = fig.add_axes([12 / w, 9.5 / h, (w - 13) / w, (h - 9.5 - 10) / h])
    allv = []
    for pair, mk, lab_ in [("P1", "o", "6K vs 5K"), ("P2", "s", "1K vs 377")]:
        d = per_block(pair)
        part = d.partial_section.values
        ax.scatter(d.comp_r[~part], d.nicheM_r[~part], s=13, marker=mk, color="0.35", lw=.3, edgecolor="w", zorder=3, label=lab_)
        ax.scatter(d.comp_r[part], d.nicheM_r[part], s=13, marker=mk, facecolor="none", edgecolor="0.35", lw=.7, zorder=3)
        allv.append(d[["comp_r", "nicheM_r"]])
    v = pd.concat(allv)
    rho, p = spearmanr(v.comp_r, v.nicheM_r)
    ax.axhline(0, color="0.85", lw=.5, zorder=0)
    ax.set_xlim(0, 1.02); ax.set_ylim(-.6, 1.02)
    ax.set_xlabel("composition r", labelpad=1); ax.set_ylabel("niche-proportion r", labelpad=1)
    ax.text(.04, .97, f"ρ = {rho:.2f}\nP = {pfmt(p)}\nn = {len(v)} blocks", transform=ax.transAxes, va="top",
            fontsize=6.5, linespacing=1.15)
    ax.legend(loc=(.0, .33), fontsize=6.5, handletextpad=.1, borderaxespad=.1, labelspacing=.2, title="independent IBD cohort",
              title_fontsize=6.5, alignment="left")
    return save(fig, "D_niche_prop"), dict(rho=rho, p=p, n=len(v))


def run_vs_platform(w=52, h=66, title="Between platforms ≈\nrun to run (healthy)"):
    d = pd.read_csv(SR / "rep_P3_per_block.csv")
    d["t"] = d.block.str[:3]
    d = d[d.t.isin(["APE", "ILE"])]
    rr = d[d.comparison == "within CosMx 1K"].groupby("block").nh_r_z.mean()
    bp = d[d.comparison == "between-platform"].set_index("block").nh_r_z
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))
    fig.text(0, (h - .4) / h, title, fontsize=7, weight="bold", va="top", linespacing=1.1)
    ax = fig.add_axes([12 / w, 9.5 / h, (w - 13) / w, (h - 9.5 - 10) / h])
    ax.plot([.5, 1], [.5, 1], color="0.5", lw=.5, ls=":")
    for t, name in [("APE", "appendix"), ("ILE", "ileum")]:
        b = [x for x in bp.index if x.startswith(t)]
        ax.scatter(rr[b], bp[b], s=16, facecolor="none", edgecolor=S.ORGAN_COL[t], lw=.9, zorder=3, label=name)
    ax.set_xlim(.5, 1); ax.set_ylim(.5, 1); ax.set_xticks([.5, .75, 1]); ax.set_yticks([.5, .75, 1])
    ax.set_xlabel("CosMx 1K run vs run r", labelpad=1); ax.set_ylabel("CosMx 1K vs Xenium 377 r", labelpad=1)
    ax.legend(loc="lower right", fontsize=6.5, handletextpad=.1, borderaxespad=.1, labelspacing=.2)
    return save(fig, "E_run_vs_platform"), dict(n=len(bp), run=rr.round(2).to_dict(), between=bp.round(2).to_dict())


def centroids(w=168, h=56, title="Niche types match on the independent IBD cohort (CosMx 1K vs Xenium 377) and on healthy cores"):
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))
    fig.text(0, (h - .4) / h, title, fontsize=7, weight="bold", va="top")
    top, bot = 10, 15
    out = {}
    x = 0
    for pair, sub in [("P2", "independent IBD cohort, 16 blocks"), ("P3", "healthy reference, 21 cores (Xenium labels transferred)")]:
        fig.text(x / w, (h - 4.2) / h, sub, fontsize=6.5, va="top")
        xe, r = heat_pair(fig, w, h, x, bot, h - top - bot, pair, cw=2.45, lab_w=27, cbar=pair == "P3")
        out[pair] = np.round(r, 3)
        x = xe + 2
    return save(fig, "F_centroids"), out


def spec():
    """r14: Figure 6E/F (co-localization, niches + Moran) moved here as A/B; Moran scatter, coverage-ratio scatter
    and run-vs-run scatter dropped to keep one page (functions kept: moran, run_vs_platform, p2_tracks(ratio=True))."""
    r1, r2, r3, r4 = 44, 44, 58, 54
    a, _ = panel_coloc(168, r1)
    b, _ = panel_niche(168, r2)
    (c, _), (d, _), (e, _) = p1_table(74, r3), p2_tracks(46, r3, title="1K vs 377: agreement\ntracks composition", ratio=False), niche_prop(46, r3)
    f, _ = centroids(168, r4)
    return {"S9": ("Cross-platform spatial replication detail", [
        [bf.P("A", a, w=168)], [bf.P("B", b, w=168)],
        [bf.P("C", c, w=74), bf.P("D", d, w=46), bf.P("E", e, w=46)],
        [bf.P("F", f, w=168)]])}


if __name__ == "__main__":
    for fn in (p1_table, p2_tracks, moran, niche_prop, run_vs_platform, centroids):
        print(fn.__name__, fn()[1])

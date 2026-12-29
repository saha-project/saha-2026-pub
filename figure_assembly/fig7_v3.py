"""Figure 6 (r13; was Figure 7 v3): combining cohorts and platforms, what carries over. Purely technical.
A  schematic (fig7a_schematic_draft): three cohorts, their platforms, integrate -> composition -> spatial organization.
B  integration UMAP: panels/v3_S2_3way_seed3_umap_coords.parquet (v16: 3-way scANVI on the 54k subsample, seed 3).
C  cohort 2 ileum per-sample composition, CosMx 1K vs Xenium 377: D_platform/source_data/dulai/5b_label_transfer_composition.csv
D  same cohort 2 block on CosMx 6K and Xenium 5K (rectum: no cohort 2 ileum block has 6K/5K): B_ibd cache
E  (r14) per-block epithelial inflammation score, CosMx 1K vs Xenium 377 (+ 6K/5K order): B_ibd/ibd_biology
F  (r14) plasma CLR vs the epithelial score from the other platform: B_ibd/ibd_biology/axis_*.csv
panel_coloc / panel_niche (spatial replication, D_platform/spatial_replicability) are drawn in Figure S9 (r14).
All explanatory text lives in legends/Fig6.md.
r13: the IFN-γ / MMP9 / crypt-niche / field panels (old E, F and all of S6) are withdrawn; the old module is in
_work/backup_v13/fig6_tech/. Embedding note: in the IBD integration objects 'c1' = manuscript cohort 2 and
'cosmx_c2' = manuscript cohort 1."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr
import style as S
import build_figures as bf
import fig7a_schematic_draft as f7a

BI = bf.AN / "B_ibd"
SR = bf.AN / "D_platform/spatial_replicability"


def save(fig, name):
    p = bf.PAN / f"v3_F7_{name}.png"
    fig.savefig(p, dpi=450)
    plt.close(fig)
    return p


def pfmt(p):
    if p >= 0.001:
        return f"{p:.2g}"
    m, e = f"{p:.1e}".split("e")
    return f"{m} × 10$^{{{int(e)}}}$"  # r9: mathtext; the Unicode superscript minus is missing from the font (rendered as boxes)


# ------------------------------------------------------------------ B: integration UMAP
# v4: drawn from the cohort 2-weighted scANVI embedding (old Fig 2D), in the style of
# B_ibd/figures/P10_umap_by_cohort.png. panels/v3_IBD_umap3way_coords.parquet (3-way re-run) is NOT used: poor lineage
# structure (CosMx cells salt-and-pepper).
# v16: switched to the 3-way stratified re-run trained on the 54k subsample (seed 3 of 6; Cayuga
# cell_resource_2026/B_ibd_umap_seeds, local copy B_ibd/integration_3way/seeds/). kNN-30 same-platform fraction in
# latent space 0.81 (Xenium; 0.78 in UMAP space) vs ~0.93 for the 602k-trained re-run; 6 seeds 0.81-0.82.
UMAP_FILE = bf.PAN / "v3_S2_3way_seed3_umap_coords.parquet"
DS_COHORT = {"cosmx_c1": "cohort 2", "xenium_c1": "cohort 2", "cosmx_c2": "cohort 1"}  # integration-object naming
CT_NAME = {"Epithelial": "epithelial", "Mesenchymal": "mesenchymal", "Endothelial": "endothelial", "Myeloid": "myeloid",
           "T/NK": "T/NK", "B": "B", "Plasma": "plasma", "Neuron": "neuronal", "Unknown": "unassigned"}
GREY = "#dedede"


COHORT_PLAT = {("cosmx_c2", "cosmx"): "Crohn's disease · CosMx 6K", ("cosmx_c1", "cosmx"): "independent IBD · CosMx 6K",
               ("xenium_c1", "xenium"): "independent IBD · Xenium 5K"}  # integration-object naming -> manuscript
COHORT_PLAT_COL = {"Crohn's disease · CosMx 6K": S.COHORT_COL["cohort 1"], "independent IBD · CosMx 6K": S.COSMX,
                   "independent IBD · Xenium 5K": S.XENIUM}


def panel_umap(w=80, h=54, title="Lineages form shared clusters across cohorts"):
    """v16 (old preprint Fig 5b layout): two square maps side by side, cohort·platform | lineage, key under each."""
    u = pd.read_parquet(UMAP_FILE).sample(frac=1, random_state=0)
    u["grp"] = [COHORT_PLAT.get(k) for k in zip(u.dataset, u.platform)]
    assert u.grp.notna().all(), set(zip(u.dataset, u.platform))
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))
    fig.text(0, (h - .4) / h, title, fontsize=7, weight="bold", va="top")
    gap, top, keyh = 3.0, 9.5, 9.6
    sz = min((w - gap) / 2, h - top - keyh)
    x0 = 0
    lin = [(CT_NAME[c], S.LINEAGE_COL[c]) for c in CT_NAME if c in set(u.ct_major)]
    for i, (ttl, col, items, ncol) in enumerate([
            ("Cohort · platform", u.grp.map(COHORT_PLAT_COL), [(k, v) for k, v in COHORT_PLAT_COL.items()], 1),
            ("Lineage", u.ct_major.map(S.LINEAGE_COL), lin, 3)]):
        x = x0 + i * (sz + gap)
        a = fig.add_axes([x / w, (h - top - sz) / h, sz / w, sz / h])
        a.scatter(u.u1, u.u2, s=.15, c=col, lw=0, rasterized=True)
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
        a.set_title(ttl, pad=1.5, fontsize=7, weight="bold")
        nrow = -(-len(items) // ncol)  # column-major; each column as wide as its longest label
        cols = [items[k * nrow:(k + 1) * nrow] for k in range(ncol)]
        cx = np.cumsum([0] + [max(len(l) for l, _ in cc) * 1.1 + 3.4 for cc in cols[:-1]])
        for j, (lab_, c) in enumerate(items):
            xx, yy = x + cx[j // nrow], h - top - sz - 2.4 - (j % nrow) * 2.8
            fig.text(xx / w, yy / h, "●", color=c, fontsize=6.5, va="center")
            fig.text((xx + 2.0) / w, yy / h, lab_, fontsize=6.5 if ncol == 1 else 6, va="center")
    return save(fig, "B_integration_umap"), len(u)


# ------------------------------------------------------------------ C: cohort 2 ileum composition, CosMx 1K vs Xenium 377
def panel_comp(w=42, h=46, title="Same lineages,\ntwo platforms"):
    lt = pd.read_csv(bf.AN / "D_platform/source_data/dulai/5b_label_transfer_composition.csv")
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))
    sq = w - 10
    sq = min(sq, h - 17.5)
    a = fig.add_axes([9 / w, (h - 10.5 - sq) / h, sq / w, sq / h])
    for t, d in lt.groupby("cell_type_broad"):
        a.scatter(d.cosmx, d.xenium, s=9, color=S.LINEAGE_COL[t], lw=.2, edgecolor="w")
    a.plot([0, .7], [0, .7], color="0.5", lw=.5, ls=":")
    r, p = spearmanr(lt.cosmx, lt.xenium)
    a.set_xlim(0, .7); a.set_ylim(0, .7); a.set_xticks([0, .3, .6]); a.set_yticks([0, .3, .6])
    a.set_xlabel("CosMx 1K fraction", labelpad=1); a.set_ylabel("Xenium 377 fraction", labelpad=1)
    a.text(.97, .03, f"ρ = {r:.2f}\nP = {pfmt(p)}\nn = {len(lt)}", transform=a.transAxes, va="bottom", ha="right",
           fontsize=6.5, linespacing=1.15)  # r7: lower-right corner is free of points
    fig.text(0, (h - .4) / h, title, fontsize=7, weight="bold", va="top", linespacing=1.1)
    fig.text(0, (h - 7.0) / h, "IBD cohort, ileum, sample × lineage", fontsize=6.5, va="top")
    return save(fig, "C_cohort2_composition"), dict(rho=r, p=p, n=len(lt), samples=lt.donor_core.nunique())


# ------------------------------------------------------------------ D: same cohort 2 sample, CosMx 6K vs Xenium 5K
# No cohort 2 ileum block was run on CosMx 6K or Xenium 5K: the 6K/5K pairs are 4 rectum blocks (1_panel_pairs.csv,
# "6K∩5K: rectum 4"). Each platform carries its own published annotation (B_ibd cache ct_major, Dulai 8-type
# vocabulary). Shown: I0400, the median-r pair of the three pairs where both sections cover the block (the Xenium 5K
# section of I0380 has 3,767 cells, a partial section). All four r values are drawn in the strip below the bars.
D_ORDER = ["Epithelial", "Mesenchymal", "Endothelial", "Myeloid", "T/NK", "B", "Plasma", "Neuron"]
D_SHOW = "I0400"
D_PARTIAL = {"I0380"}  # Xenium 5K section is partial (3,767 cells)


def d_comp():
    out = {}
    for ds, plat in [("C2_CosMx6K", "CosMx 6K"), ("C2_Xenium5K", "Xenium 5K")]:
        d = pd.read_parquet(BI / f"cache/{ds}.parquet", columns=["patient", "x_um", "y_um", "ct_major"])
        out[plat] = d
    rs = {}
    for pt in sorted(out["CosMx 6K"].patient.unique()):
        f = [out[k][out[k].patient == pt].ct_major.value_counts(normalize=True).reindex(D_ORDER).fillna(0) for k in out]
        rs[pt] = pearsonr(*f)
    return out, rs


D_ZOOM_UM, D_ZOOM_H_UM = 400, 450  # r8: zoom-ins 400 µm wide x 450 µm tall (portrait tiles use the row height)


def mixed_box(x, y, lab, size=(D_ZOOM_UM / 1000, D_ZOOM_H_UM / 1000), step=.05, k=2, sep=1.0):
    """r8: k zoom windows (x0, y0, entropy) with the most mixed lineages: maximal Shannon entropy of the lineage
    fractions among windows holding >= 70 % of the densest window's cell count (so empty edges are never chosen);
    each further window is the best one whose center lies >= sep mm from every window already chosen (a different
    tissue region)."""
    nx, ny = (int(round(v / step)) for v in size)
    xe, ye = np.arange(x.min(), x.max() + step, step), np.arange(y.min(), y.max() + step, step)
    def win(m):
        H = np.histogram2d(x[m], y[m], [xe, ye])[0]
        C = np.pad(H.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        return C[nx:, ny:] - C[:-nx, ny:] - C[nx:, :-ny] + C[:-nx, :-ny]
    cnt = {t: win(lab == t) for t in D_ORDER}
    tot = sum(cnt.values())
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -sum(np.where(c > 0, c / tot * np.log(c / tot), 0) for c in cnt.values())
    ent[tot < .7 * tot.max()] = -1
    X, Y = np.meshgrid(xe[:ent.shape[0]], ye[:ent.shape[1]], indexing="ij")
    out = []
    for _ in range(k):
        i, j = np.unravel_index(np.argmax(ent), ent.shape)
        out.append((xe[i], ye[j], ent[i, j]))
        ent[np.hypot(X - xe[i], Y - ye[j]) < sep] = -1
    return out


def panel_pair(w=168, h=62, title="The same block on CosMx 6K and Xenium 5K: compositions correlate (r = 0.86; 0.48–0.94 over the three fully covered blocks)"):
    """Serial sections of one cohort 2 rectum block on CosMx 6K and Xenium 5K: whole-section maps, a 400 µm zoom with
    the most mixed lineages on each platform (chosen independently: the two sections are not registered), lineage
    fractions and r for all four blocks."""
    data, rs = d_comp()
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))
    fig.text(0, (h - .4) / h, title, fontsize=7, va="top", weight="bold")
    fig.text(0, (h - 3.6) / h, "independent IBD cohort, rectum block, serial sections; each platform with its own published "
             "annotation", fontsize=6.5, va="top")
    g, mid = 1.2, 2.6
    sz = (w - 4 * g - mid) / 6  # r8: per platform: section + two zoom-ins (two tissue regions)
    ytop = h - 10.5
    lim, zs, zh, fr = 4.0, D_ZOOM_UM / 1000, D_ZOOM_H_UM / 1000, {}
    th = sz * zh / zs  # tile height
    for k, (plat, d) in enumerate(data.items()):
        d = d[d.patient == D_SHOW]
        x, y = d.x_um.values / 1000, d.y_um.values / 1000
        x, y = x - x.min(), y - y.min()
        col = d.ct_major.map(S.LINEAGE_COL).values
        x0 = k * (3 * sz + 2 * g + mid)
        ax = fig.add_axes([x0 / w, (ytop - th) / h, sz / w, th / h])
        ax.scatter(x, y, s=.3, c=col, lw=0, rasterized=True)
        ax.set_xlim(-.05, lim); ax.set_ylim(lim * zh / zs, -.05); ax.set_aspect("equal"); ax.axis("off")
        fig.text(x0 / w, (ytop + 2.6) / h, plat, color=S.PLATFORM_COL[plat], weight="bold", fontsize=7, va="center")
        fig.text((x0 + 15) / w, (ytop + 2.6) / h, f"{len(d):,} cells", fontsize=6.5, va="center")
        if k == 1:  # one 1 mm bar (same scale on both sections), on the empty corner of the Xenium 5K section
            ax.plot([0, 1], [lim * zh / zs - .1] * 2, color="k", lw=1.2, solid_capstyle="butt")
            ax.text(.5, lim * zh / zs - .17, "1 mm", ha="center", va="bottom", fontsize=6.5)
        for n, (bx, by, ent) in enumerate(mixed_box(x, y, d.ct_major.values), 1):
            ax.add_patch(plt.Rectangle((bx, by), zs, zh, fill=False, ec="k", lw=.75))
            ax.text(bx + zs + .06, by + zh / 2, str(n), fontsize=6.5, va="center", ha="left", weight="bold",
                    bbox=dict(fc="w", ec="none", alpha=.85, pad=.3))
            zx = x0 + n * (sz + g)
            za = fig.add_axes([zx / w, (ytop - th) / h, sz / w, th / h])
            m = (x >= bx - .02) & (x < bx + zs + .02) & (y >= by - .02) & (y < by + zh + .02)
            za.scatter(x[m], y[m], s=5, c=col[m], lw=.12, edgecolor="w", rasterized=True)
            za.set_xlim(bx, bx + zs); za.set_ylim(by + zh, by); za.set_aspect("equal")
            za.set_xticks([]); za.set_yticks([])
            for sp in za.spines.values():
                sp.set_visible(True); sp.set_linewidth(.75)
            za.text(.03, .97, str(n), transform=za.transAxes, fontsize=6.5, va="top", ha="left", weight="bold",
                    bbox=dict(fc="w", ec="none", alpha=.85, pad=.4))
            if n == 1:
                fig.text((zx + sz + g / 2) / w, (ytop + 2.6) / h, f"zoom-ins 1 and 2, {D_ZOOM_UM} × {D_ZOOM_H_UM} µm", fontsize=6.5,
                         va="center", ha="center")
            if k == 1 and n == 2:
                za.plot([bx + zs - .13, bx + zs - .03], [by + zh - .025] * 2, color="k", lw=1.2,
                        solid_capstyle="butt")
                za.text(bx + zs - .08, by + zh - .04, "100 µm", ha="center", va="bottom", fontsize=6.5,
                        bbox=dict(fc="w", ec="none", alpha=.8, pad=.5))
        fr[plat] = d.ct_major.value_counts(normalize=True).reindex(D_ORDER).fillna(0)
    yb = ytop - th - 10.5
    b = fig.add_axes([6 / w, yb / h, (w / 2 - 12) / w, 6.0 / h])
    for i, (k, v) in enumerate(fr.items()):
        left = 0
        for t in D_ORDER:
            b.barh(i, v[t], left=left, color=S.LINEAGE_COL[t], height=.75, lw=0); left += v[t]
    b.set_yticks([0, 1], ["6K", "5K"]); b.invert_yaxis(); b.set_xlim(0, 1); b.set_xticks([0, .5, 1], ["0", "0.5", "1"])
    for t, c in zip(b.get_yticklabels(), ["CosMx 6K", "Xenium 5K"]):
        t.set_color(S.PLATFORM_COL[c])
    b.tick_params(axis="y", length=0, pad=1)
    b.set_xlabel("fraction of cells", labelpad=1)
    r, p = rs[D_SHOW]
    b.set_title(f"composition, this block: r = {r:.2f}", fontsize=6.5, loc="left", pad=1.5)
    sa = fig.add_axes([(w / 2 + 6) / w, (yb + 5.5) / h, (w / 2 - 12) / w, 1 / h])
    for i, t in enumerate(D_ORDER):  # r7: lineage key under D (was "colors as in B")
        xx, yy = w / 2 + 4 + (i % 4) * 20.5, yb - .4 - (i // 4) * 3.0
        fig.text(xx / w, yy / h, "●", color=S.LINEAGE_COL[t], fontsize=7, va="center")
        fig.text((xx + 2.4) / w, yy / h, CT_NAME[t], fontsize=7, va="center")
    full = [pt for pt in rs if pt not in D_PARTIAL]  # the partial Xenium 5K section is left out (legend)
    vals = np.array([rs[pt][0] for pt in full])
    sa.scatter(vals, np.zeros(len(vals)), s=12, color=["k" if pt == D_SHOW else "0.6" for pt in full], zorder=3,
               clip_on=False)
    sa.set_xlim(0, 1); sa.set_yticks([]); sa.set_xticks([0, .5, 1], ["0", "0.5", "1"])
    for sp in ("left", "top", "right"):
        sa.spines[sp].set_visible(False)
    sa.set_title(f"composition r, {len(vals)} fully covered blocks (black, this block)",
                 fontsize=6.5,
                 loc="left", pad=2)
    return save(fig, "D_pair_6k_5k"), rs


# ------------------------------------------------------------------ E / F: spatial statistics on matched blocks
# Pairs (spatial_replicability REPORT): P1 cohort 2 CosMx 6K vs Xenium 5K (4 rectum blocks; I0380 Xenium section
# partial -> S6), P2 cohort 2 CosMx 1K vs Xenium 377 (16 blocks; 3 with > 3x cell-count mismatch -> S6), P3 healthy
# reference CosMx 1K vs Xenium 377 TMA cores (Xenium labels transferred from CosMx -> open symbols for label-based
# statistics; appendix + ileum only: pancreas CosMx labels are nearly all epithelial).
LIN8 = ["Epithelial", "Mesenchymal", "Endothelial", "Myeloid", "T/NK", "B", "Plasma", "Neuron"]
PAIR_LAB = {"P1": "IBD\n6K vs 5K", "P2": "IBD\n1K vs 377", "APE": "healthy\nappendix", "ILE": "healthy\nileum"}


def rep_groups():
    """[(label, per-block between-platform rows, transferred labels?)] in display order."""
    out = []
    for pair in ("P1", "P2"):
        d = pd.read_csv(SR / f"rep_{pair}_per_block.csv")
        out.append((PAIR_LAB[pair], d[~d.partial_section].reset_index(drop=True), False))
    d = pd.read_csv(SR / "rep_P3_per_block.csv")
    d = d[d.comparison == "between-platform"]
    for t in ("APE", "ILE"):
        out.append((PAIR_LAB[t], d[d.block.str.startswith(t)].reset_index(drop=True), True))
    return out


def run_band():
    """CosMx 1K run-vs-run nhood z r on healthy appendix / ileum cores: per-tissue medians (REPORT: 0.86-0.92)."""
    d = pd.read_csv(SR / "rep_P3_per_block.csv")
    d = d[d.comparison == "within CosMx 1K"]
    return d.groupby(d.block.str[:3]).nh_r_z.median().loc[["APE", "ILE"]].agg(["min", "max"]).values


def strip(ax, groups, col, show=None, label_based=True, chance=None):
    """One dot per block; black = the block shown in D/E (show), open = transferred labels (label-based stats only)."""
    for i, (lab_, d, transferred) in enumerate(groups):
        v = d[col].values
        x = i + np.random.default_rng(i).uniform(-.16, .16, len(v))
        hi = (d.block == show).values if show else np.zeros(len(v), bool)
        op = transferred and label_based
        ax.scatter(x[~hi], v[~hi], s=14, lw=.7, zorder=3, facecolor="none" if op else "0.55",
                   edgecolor="0.35" if op else "w")
        if hi.any():
            ax.scatter(x[hi], v[hi], s=18, color="k", lw=.4, edgecolor="w", zorder=4)
        ax.plot([i - .3, i + .3], [np.median(v)] * 2, color="k", lw=1.2, zorder=5, solid_capstyle="butt")
    if chance is not None:
        ax.axhline(chance, color="0.5", lw=.6, ls="--", zorder=1)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=6.5, linespacing=1.0)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlim(-.6, len(groups) - .4)


def panel_coloc(w=166, h=46, show="I0400", title="Lineage co-localization replicates across platforms on matched blocks"):
    nh = pd.read_csv(SR / "stats/P1_nhood.csv")
    nh = nh[nh.block == show]
    ok = nh.groupby(["l1", "l2"])[["n1", "n2"]].min().min(1) >= 20  # as 03_replicate: both lineages >= 20 cells on both
    z = nh.pivot_table(index=["l1", "l2"], columns="platform", values="z").loc[ok[ok].index].dropna()
    a_, b_ = z["CosMx 6K"].values, z["Xenium 5K"].values
    r = pearsonr(a_, b_)[0]
    groups = rep_groups()
    lo, hi_ = run_band()
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))
    fig.text(0, (h - .4) / h, title, fontsize=7, weight="bold", va="top")
    top, bot = 6.0, 9.5
    sq = h - top - bot
    # left: one block, 35 lineage pairs
    sw = 46  # scatter width (axes scaled separately)
    ax = fig.add_axes([11 / w, bot / h, sw / w, sq / h])
    homo = np.array([i[0] == i[1] for i in z.index])
    ax.axhline(0, color="0.85", lw=.5, zorder=0); ax.axvline(0, color="0.85", lw=.5, zorder=0)
    ax.scatter(a_[~homo], b_[~homo], s=12, color="0.45", lw=.3, edgecolor="w", zorder=3, label="two lineages")
    ax.scatter(a_[homo], b_[homo], s=14, color="k", marker="D", lw=.3, edgecolor="w", zorder=3, label="within a lineage")
    k, c0 = np.polyfit(a_, b_, 1)
    xs = np.array([a_.min(), a_.max()]) * 1.05
    ax.plot(xs, k * xs + c0, color="0.3", lw=.6, ls=":", zorder=2)
    for (l1, l2), lab_, dx, dy, ha in [(("Epithelial", "Epithelial"), "epithelial–epithelial", -2, -20, "right"),
                                       (("Epithelial", "Mesenchymal"), "epithelial–\nmesenchymal", 2, 22, "left")]:
        xa, ya = z.loc[(l1, l2)]
        ax.annotate(lab_, (xa, ya), (xa + dx, ya + dy), fontsize=6.5, ha=ha, va="center", linespacing=1.0,
                    arrowprops=dict(arrowstyle="-", lw=.4, color="0.4", shrinkA=0, shrinkB=1.5))
    ax.set_xlabel("CosMx 6K enrichment z", labelpad=1, color=S.PLATFORM_COL["CosMx 6K"])
    ax.set_ylabel("Xenium 5K enrichment z", labelpad=1, color=S.PLATFORM_COL["Xenium 5K"])
    ax.text(.04, .97, f"block {show}\nr = {r:.2f}\nn = {len(z)} pairs", transform=ax.transAxes, va="top", fontsize=6.5,
            linespacing=1.1)
    for k, (mk, c, t) in enumerate([("o", "0.45", "two lineages"), ("D", "k", "a lineage with itself")]):
        ax.scatter([.6], [.17 - k * .1], s=12, marker=mk, color=c, transform=ax.transAxes, clip_on=False)
        ax.text(.63, .17 - k * .1, t, transform=ax.transAxes, fontsize=6.5, va="center")
    # middle: between-platform r per block; right: sign agreement per block
    x1 = 11 + sw + 13
    wa = (w - x1 - 11) / 2
    for j, (col, ylab, ttl) in enumerate([("nh_r_z", "between-platform r (z)", "agreement of all pairs, per block"),
                                          ("nh_sign_agree", "pairs with the same sign", "direction of each pair, per block")]):
        a = fig.add_axes([(x1 + j * (wa + 11)) / w, bot / h, wa / w, sq / h])
        if j == 0:
            a.axhspan(lo, hi_, color="0.88", lw=0, zorder=0)
            a.add_patch(plt.Rectangle((-.5, .04), .25, .05, color="0.88", lw=0))
            a.text(-.2, .065, "CosMx 1K run vs run", fontsize=6.5, color="0.4", va="center")
            strip(a, groups, col, show=show)
            a.set_ylim(0, 1.02)
        else:
            strip(a, groups, col, show=show, chance=.5)
            a.text(-.5, .51, "chance", fontsize=6.5, color="0.5", va="bottom")
            a.set_ylim(.4, 1.02)
        a.set_ylabel(ylab, labelpad=1)
        a.set_title(ttl, fontsize=6.5, loc="left", pad=2)
    stats = {g[0].replace("\n", " "): (len(g[1]), round(g[1].nh_r_z.median(), 2), round(g[1].nh_sign_agree.median(), 2))
             for g in groups}
    return save(fig, "E_colocalization"), dict(r_show=r, n_pairs=len(z), band=(lo, hi_), groups=stats)


NICHE_NAME = {"Epithelial": "epithelial", "Mesenchymal": "mesenchymal", "Endothelial": "endothelial",
              "Myeloid": "myeloid", "T/NK": "T/NK", "B": "B", "Plasma": "plasma", "Neuron": "neuronal"}


def matched_centroids(pair):
    """(CosMx matrix, Xenium matrix, r per niche, names, (platform names)) ordered by matched r, unmatched last."""
    d = pd.read_csv(SR / f"niche_matched_centroids_{pair}.csv")
    pa, pb = sorted(d.platform.unique())
    piv = {p: d[d.platform == p].pivot(index="niche", columns="lineage", values="value")[LIN8] for p in (pa, pb)}
    r = d.groupby("niche").r.first()
    order = r.sort_values(ascending=False).index
    mean = (piv[pa] + piv[pb]) / 2
    names = []
    for n in order:  # from the mean of the two matched centroids: dominant (>= 0.7), "<top>, mixed" (>= 0.45), top two
        s = mean.loc[n].sort_values(ascending=False)
        a1, a2 = NICHE_NAME[s.index[0]], NICHE_NAME[s.index[1]]
        names.append("unmatched" if r[n] < .5 else a1 if s.iloc[0] >= .7 else f"{a1}, mixed" if s.iloc[0] >= .45
                     else f"{a1} + {a2}")
    return piv[pa].loc[order].values, piv[pb].loc[order].values, r.loc[order].values, names, (pa, pb)


def heat_pair(fig, w, h, x0, y0, hh, pair, cw=3.1, lab_w=28, cbar=True):
    """Two side-by-side centroid heatmaps (rows = matched niches) with r per niche; returns right edge (mm)."""
    A, B, r, names, (pa, pb) = matched_centroids(pair)
    gap = 2.0
    hw = cw * len(LIN8)
    ims = []
    for k, (M, p) in enumerate([(A, pa), (B, pb)]):
        x = x0 + lab_w + k * (hw + gap)
        a = fig.add_axes([x / w, y0 / h, hw / w, hh / h])
        ims.append(a.imshow(M, cmap=S.SEQ_CMAP, vmin=0, vmax=1, aspect="auto"))
        a.set_xticks(range(len(LIN8)), [NICHE_NAME[l] for l in LIN8], rotation=90, fontsize=6.5)
        a.set_yticks(range(len(names)), names if k == 0 else [], fontsize=6.5)
        a.tick_params(length=0, pad=1.5)
        a.set_title(p, fontsize=7, color=S.PLATFORM_COL[p], weight="bold", pad=2)
        for sp in a.spines.values():
            sp.set_visible(False)
    xr = x0 + lab_w + 2 * hw + gap + 1.2
    ra = fig.add_axes([xr / w, y0 / h, 6 / w, hh / h])
    ra.set_xlim(0, 1); ra.set_ylim(len(r) - .5, -.5); ra.axis("off")
    ra.text(.05, -.75, "r", fontsize=7, va="bottom", style="italic")
    for i, v in enumerate(r):
        ra.text(.05, i, f"{v:.2f}", fontsize=6.5, va="center", color="k" if v >= .8 else "0.5")
    if cbar:
        ca = fig.add_axes([(xr + 7.5) / w, (y0 + hh * .2) / h, 1.4 / w, hh * .6 / h])
        cb = fig.colorbar(ims[0], cax=ca, ticks=[0, .5, 1])
        cb.ax.tick_params(labelsize=6.5, length=1.5, pad=1); cb.outline.set_linewidth(.4)
        cb.set_label("fraction of\nneighbors", fontsize=6.5, labelpad=2)
    return (xr + 7.5 + 12 if cbar else xr + 7), r


def panel_niche(w=166, h=46, title="Niche types and spatially patterned genes match between platforms"):
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))
    fig.text(0, (h - .4) / h, title, fontsize=7, weight="bold", va="top")
    top, bot = 9.5, 16
    fig.text(0, (h - 4.0) / h, "niches clustered on each platform separately, independent IBD cohort, 4 blocks", fontsize=6.5, va="top")
    xe, r = heat_pair(fig, w, h, 0, bot, h - top - bot, "P1", cw=3.6)
    groups = rep_groups()
    x1 = xe + 9
    a = fig.add_axes([x1 / w, bot / h, (w - x1 - 1) / w, (h - top - bot + 1) / h])
    strip(a, groups, "mo_det_top10_overlap", show="I0400", label_based=False, chance=.1)
    a.text(-.5, .115, "chance", fontsize=6.5, color="0.5", va="bottom")
    a.set_ylim(0, 1.02); a.set_yticks([0, .5, 1])
    a.set_ylabel("top-decile overlap", labelpad=1)
    a.set_title("top spatially autocorrelated genes (Moran's I)", fontsize=6.5, loc="left", pad=2)
    ov = {g[0].replace("\n", " "): (len(g[1]), round(g[1].mo_det_top10_overlap.median(), 2)) for g in groups}
    return save(fig, "F_niches_moran"), dict(centroid_r=np.round(r, 3), overlap=ov)


# ------------------------------------------------------------------ E / F (r14): IBD biology on robust readouts
# Source: B_ibd/ibd_biology (REPORT.md). E exploratory (04_block_agreement.py; null draws saved by 06_null_draws.py);
# F pre-stated (05_axis_crossplatform.py; 1 of 10 outcomes replicates). Tissue-centred = minus the tissue mean per platform.
BIO = BI / "ibd_biology"
TIS_MK = {"Ileum": "o", "Rectum": "s"}
EPI_SCORE = "epithelial gene score"


def centred(df, cols):
    return df[cols] - df.groupby("tissue")[cols].transform("mean")


def state_scatter(ax, x, y, d, s=26):
    for (t, st), g in d.groupby(["tissue", "state"]):
        ax.scatter(x[g.index], y[g.index], s=s, marker=TIS_MK[t], color=S.STATE_COL[st], lw=.4, edgecolor="w", zorder=3)
    ax.axhline(0, color="0.88", lw=.5, zorder=0); ax.axvline(0, color="0.88", lw=.5, zorder=0)


def state_key(fig, w, h, x0, y0, step=2.9):
    items = [("o", S.STATE_COL["Inflamed"], "inflamed", 0, 0), ("o", S.STATE_COL["Non-inflamed"], "non-inflamed", 0, 1),
             ("o", S.STATE_COL["Healthy"], "healthy", 0, 2), ("o", "0.4", "ileum", 1, 0), ("s", "0.4", "rectum", 1, 1)]
    for mk, c, t, col, row in items:
        a = fig.add_axes([(x0 + col * 19) / w, (y0 - row * step - 1) / h, 2 / w, 2 / h]); a.axis("off")
        a.scatter([0], [0], marker=mk, s=14, color=c, lw=0); a.set_xlim(-1, 1); a.set_ylim(-1, 1)
        fig.text((x0 + col * 19 + 2.4) / w, (y0 - row * step) / h, t, fontsize=6.5, va="center")


def panel_epi(w=96, h=96, title="Two platforms agree on each block's epithelial gene score"):
    d = pd.read_csv(BIO / "block_values.csv").set_index("unit")
    c = centred(d, ["1K[UP_EPI]", "377[UP_EPI]"])
    x, y = c["1K[UP_EPI]"], c["377[UP_EPI]"]
    rho, p = spearmanr(x, y)
    ref = pd.read_csv(BIO / "block_agreement.csv").query("x == '1K[UP_EPI]' and tissue_centred")
    assert np.isclose(rho, ref.rho.iloc[0]), (rho, ref)
    null = pd.read_csv(BIO / "block_agreement_null_draws.csv").rho.values
    nref = pd.read_csv(BIO / "block_agreement_null.csv").set_index("set").loc["all"]
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))
    fig.text(0, (h - .4) / h, title, fontsize=7, weight="bold", va="top")
    fig.text(0, (h - 4.0) / h, "independent IBD cohort, same 16 blocks, adjacent sections; one point per block", fontsize=6.5, va="top")
    x0, yb, sw, sh = 11, 28, w - 13, h - 28 - 9.5
    ax = fig.add_axes([x0 / w, yb / h, sw / w, sh / h])
    state_scatter(ax, x, y, d)
    for u in ("I0284_Rectum", "I0286_Rectum"):
        ax.annotate(u.replace("_Rectum", "-R"), (x[u], y[u]), (6, -2), textcoords="offset points", fontsize=6.5,
                    va="center", arrowprops=dict(arrowstyle="-", lw=.4, color="0.4", shrinkA=0, shrinkB=2))
    ax.text(.03, .97, f"ρ = {rho:.2f}\nP = {pfmt(p)}\nn = {len(x)} blocks", transform=ax.transAxes, va="top",
            fontsize=6.5, linespacing=1.15)
    ax.set_xlabel(f"{EPI_SCORE}, CosMx 1K", labelpad=1)
    ax.set_ylabel(f"{EPI_SCORE}, Xenium 377", labelpad=1)
    ins = ax.inset_axes([.62, .07, .36, .3])
    ins.hist(null, bins=np.linspace(-1, 1, 41), color="0.7", lw=0)
    ins.axvline(rho, color="k", lw=1)
    ins.set_xlim(-1, 1); ins.set_xticks([-1, 0, 1]); ins.set_yticks([])
    ins.tick_params(labelsize=6.5, length=1.5, pad=1)
    for sp in ("left", "top", "right"):
        ins.spines[sp].set_visible(False)
    ins.set_title(f"random gene sets\nP = {nref.p_perm:.3f}", fontsize=6.5, pad=1.5, linespacing=1.0)
    ins.patch.set_alpha(0)
    state_key(fig, w, h, -9.5 + x0, 14.5)
    # strip: the 4 rectum blocks on CosMx 6K and Xenium 5K (raw score, standardized within platform)
    C = pd.read_csv(BIO / "epi_composites.csv")
    C = C[C.dataset.isin(["C2_CosMx6K", "C2_Xenium5K"]) & (C.gene == "[UP_EPI]") & (C.set == "all")]
    sa = fig.add_axes([(x0 + 44) / w, 9.0 / h, (w - x0 - 46) / w, 6.5 / h])
    ranks = {}
    for k, (ds, plat) in enumerate([("C2_CosMx6K", "CosMx 6K"), ("C2_Xenium5K", "Xenium 5K")]):
        g = C[C.dataset == ds].set_index("unit")
        z = (g.adj - g.adj.mean()) / g.adj.std()
        ranks[plat] = list(z.sort_values().index.str.replace("_Rectum", ""))
        for u, v in z.items():
            part = plat == "Xenium 5K" and u.startswith("I0380")
            sa.scatter(v, k, s=22, marker="s", lw=.8, zorder=3,
                       facecolor="none" if part else S.STATE_COL[g.state[u]], edgecolor=S.STATE_COL[g.state[u]])
    assert ranks["CosMx 6K"] == ranks["Xenium 5K"], ranks
    sa.set_yticks([0, 1], ["CosMx 6K", "Xenium 5K"]); sa.set_ylim(1.6, -.6)
    for t, c_ in zip(sa.get_yticklabels(), ["CosMx 6K", "Xenium 5K"]):
        t.set_color(S.PLATFORM_COL[c_])
    sa.tick_params(axis="y", length=0, pad=1)
    sa.set_xlabel("score (z within platform)", labelpad=1)
    for sp in ("left", "top", "right"):
        sa.spines[sp].set_visible(False)
    sa.set_title("rectum blocks: same order", fontsize=6.5, loc="left", pad=2)
    return save(fig, "E_epithelial_state"), dict(rho=rho, p=p, n=len(x), null=(nref.null_median, nref.null_95, nref.p_perm),
                                                 order=ranks["CosMx 6K"], quiet={u: (round(x[u], 2), round(y[u], 2))
                                                 for u in ("I0284_Rectum", "I0286_Rectum")})


def panel_plasma(w=70, h=96, title="Plasma-cell share rises with the\nscore across platforms (exploratory)"):
    v = pd.read_csv(BIO / "axis_block_values.csv").set_index("unit")
    T = pd.read_csv(BIO / "axis_tests.csv").query("outcome == 'CLR_Plasma' and kind == 'cross' and mode == 'centred'")
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))
    fig.text(0, (h - .4) / h, title, fontsize=7, weight="bold", va="top", linespacing=1.1)
    fig.text(0, (h - 10.6) / h, "plasma-cell share (CLR) vs epithelial score; 16 blocks", fontsize=6.5, va="top")
    out = {}
    ph = (h - 16 - 2 * 9.5 - 4) / 2
    for k, (sc, oc, sp, op, dirn) in enumerate([("S377", "CLR_Plasma@1K", "Xenium 377", "CosMx 1K", "S377->1K"),
                                                ("S1K", "CLR_Plasma@377", "CosMx 1K", "Xenium 377", "S1K->377")]):
        c = centred(v, [sc, oc])
        rho, p = spearmanr(c[sc], c[oc])
        t = T[T.direction == dirn].iloc[0]
        assert np.isclose(rho, t.rho), (rho, t)
        yb = 9.5 + (1 - k) * (ph + 9.5 + 4)
        a = fig.add_axes([11 / w, yb / h, (w - 13) / w, ph / h])
        state_scatter(a, c[sc], c[oc], v, s=22)
        a.set_xlabel(f"{EPI_SCORE}, {sp}", labelpad=1)
        a.set_ylabel(f"plasma CLR, {op}", labelpad=1)
        a.text(.03, .97, f"ρ = {rho:+.2f}\nq = {t.q:.2g}", transform=a.transAxes, va="top", fontsize=6.5, linespacing=1.15)
        out[dirn] = (rho, p, t.q)
    return save(fig, "F_plasma_axis"), out


def spec():
    """r14: E/F = IBD biology (epithelial state, plasma axis); the spatial-replication panels moved to Figure S9."""
    r1, r2, r3 = 54, 58, 96  # row heights (mm): rows fill the page
    a = f7a.draw(bf.PAN / "v3_F7_A_schematic.png", 46, r1, title="One pipeline, three cohorts")
    (b, _), (c, _) = panel_umap(80, r1), panel_comp(38, r1)
    d, _ = panel_pair(168, r2)
    e, _ = panel_epi(96, r3)
    f, _ = panel_plasma(70, r3)
    return {6: ("Cohorts and platforms agree on lineages and on a block-level epithelial gene score", [
        [bf.P("A", a, w=46), bf.P("B", b, w=80), bf.P("C", c, w=38)],
        [bf.P("D", d, w=168)],
        [bf.P("E", e, w=96), bf.P("F", f, w=70)],
    ])}


if __name__ == "__main__":  # print every number shown (for the legend / report)
    _, nb = panel_umap(); print("B cells", nb)
    _, cs = panel_comp(); print("C", cs)
    _, rs = panel_pair(); print("D", {k: (round(v[0], 3), float(v[1])) for k, v in rs.items()})
    _, es = panel_epi(); print("E", es)
    _, fs = panel_plasma(); print("F", fs)

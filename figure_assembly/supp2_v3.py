"""Supplementary Figures S4 (platform detail) and S4 (QC), v3. Redrawn at slot size from source tables (read-only).

S2  "Cross-platform calibration on shared blocks": healthy reference (A-D) and cohort 2 (E-G) from
    D_platform/source_data/{saha,dulai}/*.csv. B/E group run pairs into repeat run (same platform) vs across platforms.
    Repeat runs (consecutive sections, separate runs): healthy reference CosMx 1K EC01/EC02, SJ01, TAP03 and Xenium 377
    MS01, SJJP02; cohort 2 Xenium 377 NU03/NU04 on the 4 slide A2 rectum blocks (cohort 2 has one CosMx run per block).
    Removed in round 6: per-sample rho, background rate, cohort 2 depth, kNN mixing, UMAP by platform (the cached
    panels/v3_S2_c1heavy_umap_coords.parquet is no longer read; Figure 6B uses v3_S2_3way_seed3_umap_coords.parquet).
S4  A, B: preprint Ext Fig 3a, 3b crops (RNAscope / CosMx images). C: RNAscope_Comparison.xlsx (A_verify t12 source).
    D: per-organ QC violins redrawn from the release zarrs (healthy reference CosMx 1K, UCC runs, qc_pass cells),
    extracted on Cayuga by cell_resource_2026/s4_qc_violins/extract.py -> panels/v3_S4_qc_obs_sub30k.parquet
    (30,000 cells per organ) and panels/v3_S4_qc_summary.csv (full counts and medians).
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import style as S
import build_figures as bf

AN, PAN, NAT = bf.AN, bf.PAN, bf.NAT
DP = AN / "D_platform/source_data"
W, GAP = 168, 2
COH = {"saha": "Healthy reference", "dulai": "Independent IBD cohort"}
NEUTRAL2 = "#a6a6a6"  # repeat runs (either platform)
CROSS = S.NEUTRAL  # r7b: CosMx-vs-Xenium comparisons, neutral grey (purple was off-palette)
RNASCOPE = Path(f"{SAHA_DATA_DIR}/Projects/Old projects/202202_SAHA/"
                "Collaborations/RNAscope/RNAScope_Comparison.xlsx")
STATS = []  # (panel, test, n, value) printed by spec() for the report


def save(fig, name):
    p = PAN / f"{name}.png"
    fig.savefig(p, dpi=400)
    plt.close(fig)
    return p


def jit(n, w=.12, seed=0):
    return np.random.default_rng(seed).uniform(-w, w, n)


def slot(n):
    return (W - GAP * (n - 1)) / n


def ax_in(w, h, rect=None, l=14, b=10, t=8.5, r=2):
    """r8: margins in mm (lead: tighter S2, bigger data area) unless an explicit fractional rect is given."""
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))
    return fig, fig.add_axes(rect or (l / w, b / h, 1 - (l + r) / w, 1 - (b + t) / h))


def ptxt(p, k="q"):
    if p >= .05:
        return "ns"
    if p >= .001:
        return f"{k} = {p:.2g}"
    m, e = f"{p:.0e}".split("e")  # r8 house format: "P = 9 × 10⁻¹⁰" (mathtext in the regular font)
    return f"{k} = {m} $\\mathregular{{\\times\\,10^{{{int(e)}}}}}$"


# ---------------------------------------------------------------- S2 panels
def example_core(c, w, h):
    rho = pd.read_csv(DP / c / "2_core_spearman.csv")
    gl = pd.read_csv(DP / c / "2_gene_core_lfc.csv")
    r = rho[rho.pair == "1K∩377"].sort_values("spearman_rho")
    ex = r.iloc[len(r) // 2]
    d = gl[(gl.pair == "1K∩377") & (gl.donor_core == ex.donor_core)]
    rs, p = stats.spearmanr(d.cosmx_lcpm, d.xenium_lcpm)
    STATS.append(("S2A", f"Spearman, genes in median core {ex.donor_core}", len(d), f"rho={rs:.2f} P={p:.2g}"))
    fig, a = ax_in(w, h)
    a.scatter(d.cosmx_lcpm, d.xenium_lcpm, s=11, color=CROSS, lw=0)
    a.set_xlabel("CosMx 1K log CPM"); a.set_ylabel("Xenium 377 log CPM")
    a.set_title("Raw per-gene levels carry a per-\ngene platform scale (one sample)", loc="left")
    a.text(.97, .03, f"ρ = {rs:.2f}, {ptxt(p, 'P')}\n{len(d)} genes", transform=a.transAxes, ha="right", fontsize=7)
    return save(fig, f"v3_S2_{c}_example_core")


def core_identity(c, w, h, title):
    cid = pd.read_csv(DP / c / "2c_core_identity.csv")
    cid["grp"] = np.where(cid.comparison == "CosMx vs Xenium", 1, 0)
    same = "run pair\n(same platform)" if (cid.comparison == "CosMx run vs run").any() else "Xenium\nrun pair"  # 2026-11-24: neutral, sections not confirmed distinct
    kinds = [(0, NEUTRAL2, same), (1, CROSS, "across\nplatforms")]
    fig, a = ax_in(w, h, b=13, t=5.5 + 3 * title.count("\n"))
    for i, col, _ in kinds:
        d = cid[cid.grp == i]
        a.scatter(i - .15 + jit(len(d), .05, i), d.matched_r, s=12, color=col, lw=0, zorder=3,
                  label="same sample" if i == 1 else None)
        a.scatter(i + .15 + jit(len(d), .05, i + 5), d.unmatched_r, s=12, facecolor="w", edgecolor=col, lw=.6,
                  zorder=3, label="different sample" if i == 1 else None)
    p = stats.wilcoxon(cid.matched_r, cid.unmatched_r).pvalue
    cx = cid[cid.grp == 1]
    STATS.append((title.split(":")[0], "paired Wilcoxon same- vs different-sample r, run pairs (pooled)",
                  len(cid), f"P={p:.2g}; across platforms top-1 {cx.top1_accuracy.mean():.0%} (chance {cx.chance.mean():.0%})"
                  f"; n repeat {(cid.grp == 0).sum()}, across {(cid.grp == 1).sum()}"))
    a.axhline(0, color="0.7", lw=.5)
    a.set_xticks([0, 1], [f"{lab}\n({(cid.grp == i).sum()})" for i, _, lab in kinds], fontsize=7)
    a.set_ylabel("Pearson r, centered profiles")
    a.set_ylim(-1, 1.15); a.set_yticks([-.5, 0, .5, 1])
    a.text(.98, .97, f"same vs different\n{ptxt(p, 'P')}", transform=a.transAxes, ha="right", va="top", fontsize=7)
    a.set_title(title, loc="left"); a.set_xlim(-.5, 1.5)
    a.legend(loc="lower left", fontsize=7, handletextpad=.1, borderaxespad=.1)
    return save(fig, f"v3_S2_{c}_core_identity")


def sensitivity(c, w, h, title):
    sens = pd.read_csv(DP / c / "3_sensitivity_by_measurement.csv")
    s1 = sens[sens.panel.isin(["1K", "377"])]
    m = s1.groupby(["donor_core", "panel"]).agg(all_=("median_counts", "mean"), cell=("mean_shared_counts_1K_377", "mean"),
                                                um2=("shared_counts_per_um2_1K_377", "mean")).unstack("panel").dropna()
    fig, a = ax_in(w, h, l=12, b=9)
    mets = [("all_", "all genes,\nper cell"), ("cell", "shared,\nper cell"), ("um2", "shared, per\n100 µm²")]
    for i, (k, lab) in enumerate(mets):
        cv, xv = m[k]["1K"], m[k]["377"]
        if k == "um2":
            cv, xv = cv * 100, xv * 100
        for p_, q_ in zip(cv, xv):
            a.plot([i - .18, i + .18], [p_, q_], color="0.85", lw=.4, zorder=1)
        a.scatter(np.full(len(cv), i - .18), cv, s=11, color=S.PLATFORM_COL["CosMx 1K"], lw=0, zorder=3,
                  label="CosMx 1K" if i == 0 else None)
        a.scatter(np.full(len(xv), i + .18), xv, s=11, color=S.PLATFORM_COL["Xenium 377"], lw=0, zorder=3,
                  label="Xenium 377" if i == 0 else None)
    a.set_yscale("log"); a.set_xticks(range(3), [x[1] for x in mets], fontsize=7)
    a.set_ylim(1.2, None); a.set_ylabel("transcripts"); a.set_xlim(-.5, 2.5)
    a.set_title(title, loc="left")
    a.legend(loc="lower left", fontsize=7, handletextpad=.1, borderaxespad=.1)
    return save(fig, f"v3_S2_{c}_sensitivity")


def composition(c, w, h):
    lt = pd.read_csv(DP / c / "5b_label_transfer_composition.csv")
    lt = lt[lt.group != "PANC_A1"]  # classifier degenerate on pancreas (D_platform REPORT)
    fig, a = ax_in(w, h)
    for t, d in lt.groupby("cell_type_broad"):
        a.scatter(d.cosmx, d.xenium, s=11, color=S.LINEAGE_COL.get(t, "0.5"), lw=0)
    a.plot([0, .7], [0, .7], color="0.5", lw=.5, ls=":")
    r, p = stats.spearmanr(lt.cosmx, lt.xenium)
    STATS.append(("S2E", "Spearman, core x lineage points (not independent)", len(lt),
                  f"rho={r:.2f} P={p:.2g}, {lt.donor_core.nunique()} cores"))
    a.set_xlim(0, .7); a.set_ylim(0, .7); a.set_xticks([0, .3, .6]); a.set_yticks([0, .3, .6])
    a.set_xlabel("CosMx fraction"); a.set_ylabel("Xenium fraction (transferred)")
    a.text(.03, .97, f"ρ = {r:.2f}, {ptxt(p, 'P')}\n{lt.donor_core.nunique()} samples", transform=a.transAxes,
           ha="left", va="top", fontsize=7)  # r9: off the data at 55 mm
    a.set_title("Healthy reference: lineage fractions\nagree per sample (APE, ILE)", loc="left")
    return save(fig, f"v3_S2_{c}_composition")


def offsets(c, w, h):
    g = pd.read_csv(DP / c / "2_gene_concordance.csv")
    g = g[g.pair == "1K∩377"].copy()
    g["m"] = (g.mean_cosmx_lcpm + g.mean_xenium_lcpm) / 2
    dis = g.systematic_discordant.astype(bool)
    fig, a = ax_in(w, h)
    a.scatter(g.m[~dis], g.centred_log2_ratio[~dis], s=9, color="0.7", lw=0)
    for sgn, col in [(1, S.OFFSET_COL["pos"]), (-1, S.OFFSET_COL["neg"])]:
        k = dis & (np.sign(g.centred_log2_ratio) == sgn)
        a.scatter(g.m[k], g.centred_log2_ratio[k], s=12, color=col, lw=0,
                  label=f"{'positive' if sgn > 0 else 'negative'} offset ({k.sum()})")
    a.axhline(0, color="0.6", lw=.5)
    for gene, off in {"EPCAM": (-30, 2), "KRT20": (-30, -2), "LY6D": (5, -2)}.items():
        r = g[g.gene == gene].iloc[0]
        a.annotate(gene, (r.m, r.centred_log2_ratio), xytext=off, textcoords="offset points", fontsize=7)
    a.set_xlabel("mean log CPM"); a.set_ylabel("log2 Xenium / CosMx\n(centered)")
    a.legend(loc="lower right", fontsize=7, handletextpad=.1, borderaxespad=0)
    a.set_title(f"Per-gene platform constant for {dis.sum()}\nof {len(g)} genes (independent IBD cohort)", loc="left")
    return save(fig, f"v3_S2_{c}_offsets")


def variance(c, w, h):
    """r7b: paired raw vs per-gene-centered boxes (fig2_v3.vc_paired; source D_platform/variance_centered)."""
    from fig2_v3 import vc_paired, vc_legend
    comps = [("organ", "organ"), ("core_within_organ", "sample | organ"), ("platform", "platform"),
             ("residual_run", "residual (sample ×\nplatform + run)")]
    fig, a = ax_in(w, h, l=24, r=10, t=13)
    rem = vc_paired(a, c, comps)
    vc_legend(a, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, fontsize=7, columnspacing=.8)
    a.set_title(f"Independent IBD cohort: centering removes the offset ({rem:.0%}); other terms unchanged",
                loc="left", x=-.15, y=1.03)
    return save(fig, f"v3_S2_{c}_variance")


# ---------------------------------------------------------------- S4
def rnascope(w, h):
    df = pd.read_excel(RNASCOPE)
    assert len(df) == 12
    X = "Mean number of dots per cell"
    ys = [("CosMx RNA Mean RNA Count", "CosMx mean transcripts per cell",
           "CosMx transcripts track\nRNAscope PPIB dots"),
]
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))
    for j, (y, lab, ttl) in enumerate(ys):
        a = fig.add_axes([0.2, 0.2, 0.72, 0.6])
        r, p = stats.pearsonr(df[X], df[y]); rs, ps = stats.spearmanr(df[X], df[y])
        r11 = stats.pearsonr(*df[df["Sample ID"] != 11][[X, y]].values.T)[0]
        STATS.append(("S4C", f"Pearson/Spearman RNAscope vs {lab}, samples", 12,
                      f"r={r:.2f} P={p:.2g}; rho={rs:.2f} P={ps:.2g}; r without sample 11 = {r11:.2f}"))
        fit = stats.linregress(df[X], df[y])
        xs = np.linspace(df[X].min(), df[X].max(), 50)
        a.plot(xs, fit.intercept + fit.slope * xs, color="0.5", lw=.7, ls="--")
        a.scatter(df[X], df[y], s=12, color=S.NEUTRAL, lw=0, zorder=3)
        for sid, xv, yv in zip(df["Sample ID"], df[X], df[y]):
            a.annotate(str(sid), (xv, yv), xytext=(2, 2), textcoords="offset points", fontsize=6, color="0.4")
        a.set_xlabel("RNAscope PPIB mean dots per cell"); a.set_ylabel(lab); a.set_ylim(130, 460)
        a.set_title(ttl, loc="left")
        a.text(.03, .97,
               f"n = 12\nPearson r = {r:.2f}, {ptxt(p, 'P')}\nSpearman ρ = {rs:.2f}, {ptxt(ps, 'P')}",
               transform=a.transAxes, va="top", fontsize=6.5)
    return save(fig, "v3_S4_rnascope")


def rnascope_images(w):
    """r8 S4A (lead: box outline wrong). preprint Ext Fig 3a, redrawn on top of the source pixels: the cropped red
    rounded frame of the old panel and a stray glyph next to the zoom box are removed; the inset convention is
    applied (solid black 0.75 pt box on the source, same box around the zoom image, box aspect = zoom aspect);
    scale bars redrawn over the original grey bars at their original pixel lengths, with legible labels.
    Pixel coordinates are in the full Ext_Fig3.png (4956 x 4506) and were measured from it."""
    from PIL import Image
    from matplotlib.patches import Rectangle
    im = np.asarray(Image.open(NAT / "Ext_Fig3.png").convert("RGB")).copy()
    im[436:488, 1628:1672] = im[436:488, 1680:1724]  # stray glyph beside the source box -> neighbouring tissue
    x0, y0, x1, y1 = 153, 140, 2083, 1487  # inside the red frame
    sub = im[y0:y1, x0:x1]
    hw = w * (y1 - y0) / (x1 - x0)
    fig = plt.figure(figsize=(w * S.MM, hw * S.MM))
    a = fig.add_axes([0, 0, 1, 1]); a.imshow(sub, extent=(x0, x1, y1, y0), interpolation="lanczos"); a.axis("off")
    zx0, zy0, zx1, zy1 = 155, 142, 1227, 850  # zoom image
    cx, cy, bw = 1612, 367.5, 64  # source box centre / width in the whole-sample image
    bh = bw * (zy1 - zy0) / (zx1 - zx0)
    for r in [(zx0, zy0, zx1 - zx0, zy1 - zy0), (cx - bw / 2, cy - bh / 2, bw, bh)]:
        a.add_patch(Rectangle(r[:2], *r[2:], fill=False, ec="k", lw=.75, zorder=5))
    # scale bars (x_start, x_end, y) at the original bars; labels as printed in the source images
    for xa, xb, yy, lab in [(163, 228, 812, "20 µm"), (1238, 1335, 812, "500 µm"),
                            (162, 222, 1453, "20 µm"), (1145, 1204, 1451, "20 µm")]:
        a.add_patch(Rectangle((xa - 8, yy - 30), xb - xa + 230, 60, fc="white", ec="none", alpha=.85, zorder=6))
        a.plot([xa, xb], [yy, yy], color="k", lw=1.5, solid_capstyle="butt", zorder=7)
        a.text(xb + 12, yy, lab, fontsize=6.5, va="center", ha="left", zorder=7)
    return save(fig, "v3_S4_A_rnascope_images")


QC_MET = [("nCount_RNA", "transcripts per cell", True), ("nFeature_RNA", "genes per cell", True),
          ("nCount_negprobes", "negative-probe counts\nper cell", True), ("Area.um2", "cell area (µm²)", True),
          ("AspectRatio", "aspect ratio", False), ("Mean.PanCK", "PanCK intensity", True),
          ("Mean.CD68", "CD68 intensity", True), ("Mean.Membrane", "membrane intensity", True),
          ("Mean.CD45", "CD45 intensity", True), ("Mean.DAPI", "DAPI intensity", True)]


QC_ORG = ["APE", "COL", "ILE", "STO", "PANC", "LN"]  # r9: GI first, then every other organ with release QC flags
QC_X = [1, 2, 3, 4, 5.7, 6.7]  # thin gap between the GI organs and the rest


def qc_violins(w, h):
    """r9: all healthy-reference CosMx 1K organs whose release zarrs carry the per-cell QC flag (qc_pass): GI + PANC, LN.
    LIV, PROS and BM exist only as pre-commercial 1,000-plex (TAP) runs without qc_pass, so they are not shown.
    Source: A_verify/s4_qc_violins_all (extract_all.py on Cayuga, subsample.py) -> panels/v3_S4_qc_obs_all_sub30k.parquet."""
    d = pd.read_parquet(PAN / "v3_S4_qc_obs_all_sub30k.parquet")
    org, X = QC_ORG, QC_X
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))
    for i, (k, lab, lg) in enumerate(QC_MET):
        a = fig.add_axes([0.045 + (i % 5) * 0.197, 0.57 - (i // 5) * 0.49, 0.16, 0.37])
        a.set_title(lab if k == "nCount_negprobes" else lab.replace("\n", " "), loc="left", fontsize=7)  # horizontal title
        vals = [d.loc[d.organ == o, k].dropna().values for o in org]
        if lg:
            vals = [np.log10(v + 1) for v in vals]
        hi = np.percentile(np.concatenate(vals), 99.5)
        if k == "nCount_negprobes":  # integer counts, mostly 0-1: keep the tail to 3 counts visible
            hi = np.log10(4)
        bw = .45 if k == "nCount_negprobes" else None  # integer counts: wider kernel so 0/1/2 read as one shape
        vp = a.violinplot([np.clip(v, None, hi) for v in vals], positions=X, showextrema=False, widths=.8, bw_method=bw)
        for bd, o in zip(vp["bodies"], org):
            bd.set(facecolor=S.ORGAN_COL[o], edgecolor="none", alpha=.85)
        a.scatter(X, [np.median(v) for v in vals], s=6, color="w", edgecolor="k", lw=.4, zorder=3)
        if k == "nCount_negprobes":  # median is 0 everywhere; the mean (black bar) carries the background level
            mu = [np.log10(d.loc[d.organ == o, k].mean() + 1) for o in org]
            a.hlines(mu, np.array(X) - .3, np.array(X) + .3, color="k", lw=1.2, zorder=4)
            a.set_yticks(np.log10([1, 2, 3, 4]), ["0", "1", "2", "3"]); a.set_ylim(-.03, hi * 1.02)
        elif lg:
            top = int(np.ceil(hi))
            a.set_yticks(range(0, top + 1), ["0", "10", "100", "1k", "10k", "100k"][:top + 1])
            a.set_ylim(-.05, hi * 1.02)
        a.set_xticks(X, org, fontsize=6.5, rotation=90); a.set_xlim(.4, 7.3)
        a.tick_params(axis="x", length=0, pad=2)
    return save(fig, "v3_S4_qc_violins")


def spec():
    s3 = slot(3)
    h, hg = 70, 58  # 2026-11-23b: 55/50 -> 70/58 to fill the page (R1: half the page was blank)
    wd, we, wf = 62, 44, W - 2 * GAP - 62 - 44
    P = bf.P
    STATS.clear()
    s2 = [
        [P("A", example_core("saha", s3, h), w=s3),
         P("B", core_identity("saha", s3, h, "Healthy reference: centered profiles\nfind their own sample"), w=s3),
         P("C", sensitivity("saha", s3, h, "Transcripts per cell depend\non the gene set counted"), w=s3)],
        [P("D", composition("saha", wd, h), w=wd),
         P("E", core_identity("dulai", we, h, "Independent IBD cohort:\ncentered profile identity\n(slide A1: 6 of 16)"), w=we),
         P("F", offsets("dulai", wf, h), w=wf)],
        [P("G", variance("dulai", W, hg), w=W)],
    ]
    nat = NAT / "Ext_Fig3.png"
    s4 = [
        [P("A", rnascope_images(60.6), w=(2083 - 153) / (1487 - 140), note="preprint Ext Fig 3a, redrawn inset boxes"),
         P("B", nat, crop=(.049, .343, .435, .625), mask=[], w=.386 / .282, note="preprint Ext Fig 3b"),  # r7b: rotated side labels cropped off (now in legend)
         P("C", rnascope(56, 52), w=56 / 52)],
        [P("D", qc_violins(W, 110), w=1, h=110)],  # 2026-12-05: 170 -> 110 (violins too tall; page bottom left blank)
    ]
    for r in STATS:
        print("  STAT", *r, sep=" | ")
    return {"S4": ("Cross-platform calibration on shared blocks", s2), "S2": ("Quality control", s4)}

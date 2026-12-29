"""Assemble main figures 1-7 and supplements S1-S11 for the SAHA resource manuscript (v4 layout).
2026-11-22: the data-portal figure is S11 (supp1_v3 key "S11"); Figure 7 and S10 are the I_depth_benchmark figures,
given the standard header by bench_page() (BENCH). --final also copies every built PDF to clean/fig_final and renders
clean/fig_png at 300 dpi, so `build_figures.py --final` produces all docx figure inputs.

v4 (2026-11-14): figures come only from the figN_v3.py / suppN_v3.py modules; module file numbers are the
v3 numbers. r7 (FIGURE_PLAN_v5.md): fig2_v3 -> Figure 2, fig3_v3 -> 3, fig5_v3 -> 4, fig6_v3 -> 5, fig7_v3 -> 6,
fig4_v3 -> 3F + S5 panels.
build_spec() below is the legacy v2 layout, kept for reference and no longer built. See FIGURE_PLAN_v4.md.

Rerun:  python build_figures.py
Writes: figures/panels/*.png (regenerated panels), figures/Figure{1..7}.pdf,
        figures/SAHA_CellResource_Figures_draft.pdf
Sources are read-only (2026 re-analysis folders + preprint upload PNGs).
Panel map and status live in FIG below; FIGURE_CHECKLIST.md mirrors it.
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
from pathlib import Path
import re
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
import importlib, os, sys
sys.path.insert(0, str(Path(__file__).parent))
import style  # noqa: F401  (shared rcParams/palettes, v3)

Image.MAX_IMAGE_PIXELS = None
ROOT = Path(f"{SAHA_DATA_DIR}")
AN = ROOT / "analysis"
NAT = ROOT / "nature_2026_upload/Figures"
OUT = ROOT / "manuscript/figures"
PAN = OUT / "panels"
PAN.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "pdf.fonttype": 42, "font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
FORBIDDEN = re.compile(os.environ.get("SAHA_WORDLIST", r"(?!)"), re.I)  # house wording check; pattern set by the authors (matches nothing by default)
MM = 1 / 25.4


def save(fig, name):
    fig.savefig(PAN / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return PAN / f"{name}.png"


# ----------------------------------------------------------------- regenerated panels
def f1c_cells():
    d = pd.read_csv(AN / "A_verify/t01_per_organ.csv")
    d = d[d.organ != "total"].sort_values("cells_object")
    fig, ax = plt.subplots(figsize=(2.6, 2.2))
    ax.barh(d.organ.str.replace("_", " "), d.cells_object / 1e6, color="#3b6ea5")
    for y, (c, a) in enumerate(zip(d.cells_object, d.acquisitions)):
        ax.text(c / 1e6 + 0.05, y, f"{c / 1e6:.2f} M ({a} acq.)", va="center", fontsize=5.5)
    ax.set_xlabel("cells released (millions)")
    ax.set_title(f"v1 release: {d.cells_object.sum() / 1e6:.2f} M cells, {d.acquisitions.sum()} acquisitions", fontsize=7)
    ax.set_xlim(0, d.cells_object.max() / 1e6 * 1.45)
    return save(fig, "F1C_cells_per_organ")


def f1e_table():
    d = pd.read_csv(AN / "E_pros_depth/Fig1_depth_tier_summary_table.csv").set_index("Slide").T
    d = d.drop(index=["Panels", "Xenium->CosMx"])
    d = d.rename(index={"Protein->RNA tissue displacement (um)": "Protein->RNA displacement (um; mosaic-level)",
                        "Xenium 5K cells (QC, total_counts>=20)": "Xenium 5K cells (total_counts>=20)"})
    d.loc["Cores (CosMx)", "PROS_A3"] = "38 (37 compared)"
    d.index = [i.replace("um", "µm").replace("->", " → ") for i in d.index]
    fig, ax = plt.subplots(figsize=(4.6, 2.0))
    ax.axis("off")
    cells = [[str(v) if not isinstance(v, float) else f"{v:,.2f}" for v in r] for r in d.values]
    cells = [[f"{int(v):,}" if v.isdigit() else v for v in r] for r in cells]
    t = ax.table(cellText=cells, rowLabels=list(d.index), colLabels=list(d.columns), loc="center", cellLoc="center")
    t.auto_set_font_size(False); t.set_fontsize(5.5); t.scale(0.7, 1.15)
    t.auto_set_column_width([0, 1])
    return save(fig, "F1E_depth_tier_table")


def f1f_pbmc():
    """PBMC STAMP healthy reference, relabelled: Donor n, draw k (no timepoint codes/group names)."""
    ref = pd.read_csv(AN / "F_pbmc/tables/healthy_reference_samples.csv")
    qc = pd.read_csv(AN / "F_pbmc/tables/cosmx_spot_qc.csv").set_index("spot")
    comp = pd.read_csv(AN / "F_pbmc/tables/cosmx_reference_composition_granular_pct.csv").set_index("spot")
    order = {"PT1": 1, "PT2": 2, "PT3": 3, "PT-extra1": 4, "PT-extra2": 5, "EC1": 1, "EC2": 2, "EC3": 3}
    ref["dn"] = ref.donor.str.extract(r"(\d+)").astype(int)
    ref["o"] = ref.timepoint.map(order)
    ref = ref.sort_values(["dn", "o"])
    ref["draw"] = ref.groupby("dn").cumcount() + 1
    ref["lab"] = [f"D{a}-{b}" + ("*" if isinstance(q, str) else "") for a, b, q in zip(ref.dn, ref.draw, ref.qc_note)]
    s = ref.spot.values
    ncell = qc.loc[s, "n_cells"].sum()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.2, 2.0), gridspec_kw={"width_ratios": [1, 1.25]})
    x = np.arange(len(s))
    a1.bar(x - .2, qc.loc[s, "median_nCount_RNA"], .4, color="#1f3b63", label="WTx (18,935 genes)")
    a1.bar(x + .2, qc.loc[s, "median_nCount_1K"], .4, color="#b0b7c3", label="1K subset")
    a1.set_ylabel("median transcripts / cell"); a1.legend(fontsize=5, frameon=False)
    cols = ["tcell", "nk", "bcell", "monocyte", "neutrophil", "DC", "other"]
    names = ["T", "NK", "B", "monocyte", "neutrophil-like†", "DC", "other"]
    bot = np.zeros(len(s))
    for c, n in zip(cols, names):
        v = comp.loc[s, c].values
        a2.bar(x, v, bottom=bot, label=n, width=.8); bot += v
    a2.set_ylabel("% of cells (HieraType)"); a2.legend(fontsize=4.5, frameon=False, bbox_to_anchor=(1, 1), loc="upper left")
    for a in (a1, a2):
        a.set_xticks(x); a.set_xticklabels(ref.lab, rotation=90, fontsize=4.5)
    fig.suptitle(f"PBMC STAMP healthy reference, CosMx WTx: 9 donors, {len(s)} spots, {ncell / 1e6:.2f} M cells", fontsize=7)
    fig.text(0.01, -0.06, "Dn-k = donor n, draw k.  * low-detection draw or degraded flow cell.  "
             "† HieraType 'neutrophil' calls are monocytes (F_pbmc report).", fontsize=4.5)
    return save(fig, "F1F_pbmc_reference")


def f4cd_rna_protein():
    c = pd.read_csv(AN / "E_pros_depth/results/a3/per_marker_celltype_rho.csv")
    m = pd.read_csv(AN / "E_pros_depth/results/a3/per_marker_rho.csv")
    fig, ax = plt.subplots(figsize=(2.0, 2.2))
    data = [c.rho_celltype_matched.dropna(), c.rho_celltype_unmatched_celesta.dropna()]
    ax.boxplot(data, widths=.5, medianprops={"color": "#d55e00"})
    for i, v in enumerate(data):
        ax.scatter(np.full(len(v), i + 1) + np.random.default_rng(i).uniform(-.15, .15, len(v)), v, s=3, color="k", alpha=.4, lw=0)
    ax.set_xticks([1, 2]); ax.set_xticklabels(["matched cells,\nRNA types (10)", "unmatched,\nprotein types"])
    ax.set_ylabel("cell-type-level ρ per marker")
    ax.set_title(f"pooled median ρ = {data[0].median():.2f} (A2+A3)", fontsize=7)
    pc = save(fig, "F4C_celltype_rho")

    d = c.merge(m, on=["slide", "protein", "gene"])
    fig, ax = plt.subplots(figsize=(2.6, 2.2))
    col = {"A2": "#1f77b4", "A3": "#ff7f0e"}
    for sl, g in d.groupby("slide"):
        ax.scatter(g.rna_detect_frac, g.rho_celltype_matched, s=8, color=col[sl], label=sl, lw=0)
    ax.set_xscale("log"); ax.axvline(0.10, color="grey", ls="--", lw=.6)
    hi = d[d.rna_detect_frac >= 0.10]
    for _, r in hi.groupby("gene").rho_celltype_matched.max().sort_values().tail(5).items():
        g = d[(d.gene == _)].sort_values("rho_celltype_matched").iloc[-1]
        ax.annotate(_, (g.rna_detect_frac, g.rho_celltype_matched), fontsize=5, xytext=(2, 1), textcoords="offset points")
    ax.set_xlabel("RNA detection (fraction of cells)"); ax.set_ylabel("cell-type-level ρ (matched)")
    ax.set_title(f"detected ≥10%: median ρ = {hi.rho_celltype_matched.median():.2f} (n = {len(hi)})\n"
                 f"<10%: median ρ = {d[d.rna_detect_frac < .1].rho_celltype_matched.median():.2f} (n = {(d.rna_detect_frac < .1).sum()})",
                 fontsize=6)
    ax.legend(fontsize=5, frameon=False)
    return pc, save(fig, "F4D_detection_dependence")


def f4f_maxfuse():
    m1 = pd.read_csv(AN / "H_maxfuse/results/M1_maxfuse_label_agreement.csv")
    m2 = pd.read_csv(AN / "H_maxfuse/results/M2_summary_per_organ.csv").set_index("organ")
    k7 = m1[m1.level == "7-lineage"].set_index("organ").kappa.sort_values(ascending=False)
    k4 = m1[m1.level == "4-compartment"].set_index("organ").kappa
    fig, (a, b) = plt.subplots(1, 2, figsize=(4.6, 2.0))
    x = np.arange(len(k7))
    a.bar(x, k7.values, color="#3b6ea5", label="7 lineages")
    a.scatter(x, k4[k7.index].values, color="k", s=8, zorder=3, label="4 compartments")
    a.axhline(0, color="grey", lw=.5)
    a.set_xticks(x); a.set_xticklabels(k7.index, rotation=45)
    a.set_ylabel("Cohen's κ (SCIMAP protein vs\nmatched-RNA lineage)"); a.legend(fontsize=5, frameon=False)
    a.set_title("MaxFuse label agreement (label-free matching)", fontsize=6.5)
    o = list(k7.index)
    b.scatter(x, m2.loc[o, "median_r_null"], marker="_", s=60, color="grey", label="random-tile null")
    b.scatter(x, m2.loc[o, "median_r"], s=10, color="#d55e00", label="matched tiles", zorder=3)
    for i, og in enumerate(o):
        b.plot([i, i], [m2.loc[og, "median_r_null"], m2.loc[og, "median_r"]], color="grey", lw=.6)
    b.axhline(0, color="grey", lw=.5)
    b.set_xticks(x); b.set_xticklabels(o, rotation=45)
    b.set_ylabel("median per-tile r, RNA vs protein\nlineage composition"); b.legend(fontsize=5, frameon=False)
    b.set_title("Registered serial sections, ~0.5 mm tiles", fontsize=6.5)
    fig.tight_layout()
    return save(fig, "F4F_maxfuse_per_organ")


def f5f_heatmap():
    d = pd.read_csv(AN / "G_conch/spearman_perFOV_withinslide_primary.csv")
    r = d.pivot(index="lineage", columns="morphotype", values="rho")
    q = d.pivot(index="lineage", columns="morphotype", values="q_BH")
    r = r[sorted(r.columns)]; q = q[r.columns]
    fig, ax = plt.subplots(figsize=(3.8, 2.3))
    im = ax.imshow(r.values, cmap="RdBu_r", vmin=-.8, vmax=.8, aspect="auto")
    yy, xx = np.where(q.values < 0.05)
    ax.scatter(xx, yy, s=1.5, color="k")
    ax.set_xticks(range(r.shape[1])); ax.set_xticklabels(r.columns, fontsize=5)
    ax.set_yticks(range(r.shape[0])); ax.set_yticklabels(r.index, fontsize=5)
    ax.set_xlabel("CONCH morphotype"); plt.colorbar(im, ax=ax, label="within-slide Spearman ρ", shrink=.8)
    ax.set_title("Morphotype vs RNA lineage per FOV (n = 486; dot: BH q < 0.05)", fontsize=6.5)
    return save(fig, "F5F_morphotype_lineage_rho")


F7_SRC = AN / "B_ibd/tables/field_axes_per_section_perm1000.csv"  # single source for every Fig 7 / S6 number
F7_COL = {"Healthy": "#009E73", "Non-inflamed": "#56B4E9", "Inflamed": "#D55E00", "IBD": "#9B2226"}
F7_NW = [("Northwestern CosMx6K H", "C2_CosMx6K", "all", "full", "Healthy"),
         ("Northwestern CosMx6K NI", "C2_CosMx6K", "all", "full", "Non-inflamed"),
         ("Northwestern CosMx6K INF", "C2_CosMx6K", "all", "full", "Inflamed"),
         ("Northwestern Xenium5K H", "C2_Xenium5K", "all", "full", "Healthy"),
         ("Northwestern Xenium5K NI", "C2_Xenium5K", "all", "full", "Non-inflamed"),
         ("Northwestern Xenium5K INF", "C2_Xenium5K", "all", "full", "Inflamed"),
         ("Northwestern CosMx1K NI§", "C2_CosMx1K", "all", "shared1k", "Non-inflamed"),
         ("Northwestern CosMx1K INF§", "C2_CosMx1K", "all", "shared1k", "Inflamed")]
F7_C1 = ("C1 IBD (all cells)§", "C1_CosMx6K", "all", "shared1k", "IBD")
F7_H = ("SAHA healthy ileum§", "SAHA_H_CosMx1K", "all", "shared1k", "Healthy")
F7_REPRO = [("C1 IBD, original 19% subsample (reproduction)", "C1_CosMx6K", "nature", "full", "IBD"),
            ("C1 IBD (all cells, full gene set)", "C1_CosMx6K", "all", "full", "IBD")]


def stouffer(z):
    return z.sum() / np.sqrt(len(z)) if len(z) else np.nan


def f7_axes():
    d = pd.read_csv(F7_SRC)
    return d[d.kind.str.startswith("axis")]


def f7_sel(d, grp, cov, anc):
    _, ds, sub, gs, st = grp
    return d[(d.dataset == ds) & (d.subset == sub) & (d.geneset == gs) & (d.state == st) &
             (d.covars == cov) & (d.anchor == anc)]


def f7_c1_vs_h(d):
    """C1 vs SAHA healthy, shared genes, subset = all for BOTH (B_ibd c1_vs_sahaH_perm1000.csv
    pools healthy subsets all + noSMC, i.e. counts the 12 sections twice)."""
    from scipy import stats
    rows = []
    for cov in ["pan", "pan+composition"]:
        for anc in ["CRYPT", "MMP9"]:
            c, h = f7_sel(d, F7_C1, cov, anc), f7_sel(d, F7_H, cov, anc)
            rows.append(dict(covars=cov, axis=anc, C1_stouffer=stouffer(c.z_partial), H_stouffer=stouffer(h.z_partial),
                             n_C1_sections=len(c), n_H_sections=len(h),
                             n_C1_patients=c.patient.nunique(), n_H_donors=h.patient.nunique(),
                             mwu_p_sections=stats.mannwhitneyu(c.z_partial, h.z_partial).pvalue,
                             mwu_p_patients=stats.mannwhitneyu(c.groupby("patient").z_partial.mean(),
                                                               h.groupby("patient").z_partial.mean()).pvalue))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "fig7_c1_vs_healthy_perm1000.csv", index=False)
    return t.set_index(["covars", "axis"])


def f7_forest(groups, prefix, cmp=None):
    d = f7_axes()
    out = []
    for anc, short in [("CRYPT", "crypt-niche program"), ("MMP9", "MMP9")]:
        for cov, lab in zip(["pan", "pan+composition"], ["immune density", "+ cell-type composition"]):
            fig, ax = plt.subplots(figsize=(3.4, 0.6 + 0.17 * len(groups)))
            for k, grp in enumerate(groups):
                z = f7_sel(d, grp, cov, anc).z_partial.dropna().values
                ax.scatter(z, k + np.random.default_rng(k).uniform(-.15, .15, len(z)), s=7, color=F7_COL[grp[4]], alpha=.8, lw=0)
                Z = stouffer(z)
                ax.scatter([Z], [k], marker="D", s=14, color="k", zorder=3)
                ax.text(1.0, k, f" Z={Z:+.1f} (n={len(z)})", transform=ax.get_yaxis_transform(), va="center", fontsize=4.5)
            ax.axvline(0, color="grey", lw=.6)
            ax.set_yticks(range(len(groups))); ax.set_yticklabels([g[0] for g in groups], fontsize=5)
            t = f"{short} vs IFN-γ field: {lab}"
            if cmp is not None:
                r = cmp.loc[(cov, anc)]
                t += f"\nC1 vs healthy: section P = {r.mwu_p_sections:.2g}, patient P = {r.mwu_p_patients:.2g}"
            ax.set_title(t, fontsize=6)
            ax.set_xlabel("per-section z (dots), Stouffer Z (diamond)")
            ax.invert_yaxis()
            fig.text(0.01, -0.06, textwrap.fill("§ shared 1K/6K gene set. Northwestern H, NI and 6K/5K INF groups are 1, 1 and 2 "
                     "patients. z vs a density-preserving permutation null (1,000 permutations); z < 0 does not imply r < 0.", 110),
                     fontsize=4.5)
            fig.tight_layout(rect=(0, 0, .85, 1))
            out.append(save(fig, f"{prefix}_{anc.lower()}_{'adj' if '+' in cov else 'naive'}"))
    return out


def f7b_null_vs_obs():
    d = f7_axes()
    g = pd.concat([f7_sel(d, grp, "pan", "CRYPT") for grp in F7_NW + [F7_C1, F7_H]])
    fig, ax = plt.subplots(figsize=(2.8, 2.6))
    for st, h in g.groupby("state"):
        ax.scatter(h.null_mu, h.partial_r_real, s=10, color=F7_COL[st], label=st, lw=0)
    ax.plot([-.1, 1], [-.1, 1], "k--", lw=.6); ax.axhline(0, color="grey", lw=.5)
    ax.set_xlabel("permutation-null mean partial r"); ax.set_ylabel("observed partial r\n(crypt-niche program vs IFN-γ field)")
    ax.set_title(f"Crypt-niche axis, {len(g)} sections: observed r > 0 in {(g.partial_r_real > 0).sum()}\n"
                 "z < 0 = below the diagonal, not r < 0", fontsize=6)
    ax.legend(fontsize=5, frameon=False)
    return save(fig, "F7B_null_vs_observed_crypt")


# ----------------------------------------------------------------- panel spec
def P(L, src=None, crop=None, mask=(), w=1, status="", note="", h=None):
    return dict(L=L, src=src, crop=crop, mask=mask, w=w, status=status, note=note, h=h)


def NM(L, note, w=1, h=40, status="NEEDS-MANUAL"):
    return P(L, None, w=w, status=status, note=note, h=h)


def build_spec():
    g = {}
    g["1C"] = f1c_cells(); g["1E"] = f1e_table(); g["1F"] = f1f_pbmc()
    g["4C"], g["4D"] = f4cd_rna_protein(); g["4F"] = f4f_maxfuse(); g["5F"] = f5f_heatmap()
    cmp = f7_c1_vs_h(f7_axes())
    g["7cr"], g["7cra"], g["7mm"], g["7mma"] = f7_forest(F7_NW + [F7_C1, F7_H], "F7_forest", cmp)
    f7_forest(F7_NW + F7_REPRO + [F7_C1, F7_H], "S6_forest")  # S6 incl. reproduction of the original analysis
    g["7B"] = f7b_null_vs_obs()
    A, D, E, B, C, G, N = (AN / "A_verify", AN / "D_platform/figure", AN / "E_pros_depth/figures",
                           AN / "B_ibd/figures", AN / "C_gc/figures", AN / "G_conch", NAT)
    dsaha = D / "Fig2_platform_comparison_saha_draft.png"
    cx, ry = [0, .345, .68, 1], [0, .33, .655, 1]

    def dcell(i, j, x0=None):  # crop one panel of the 3x3 D_platform draft; white-out its own A-I letter
        x0 = cx[j] if x0 is None else x0
        return dict(src=dsaha, crop=(x0, ry[i], cx[j + 1], ry[i + 1]),
                    mask=[(x0, ry[i], cx[j] + .05, ry[i] + .065)])
    R, RV, RG = "REPLICATED", "REUSED-VALID", "REPLICATED (regenerated)"
    return {
        1: ("SAHA profiles shared tissue blocks across platforms, panels and modalities", [
            [NM("A", "Breadth tier design: 9 healthy organs + IBD/CRC/PDAC/PRCA x platform/panel (CosMx 1K/6K/64-plex protein, Xenium 377/5K/Colon); "
                "depth tier (PROS A2/A3) and PBMC STAMP tiers. Do NOT reuse preprint Fig 1a (150 individuals / 15.9M cells / 18.3B analytes).", w=1.2, h=30),
             NM("B", "Donor metadata strip (organ, sex, age bin) for the 90 patients / 115 cores; regenerate from donors table "
                 "(preprint Fig 1b built on 150-donor set).", w=0.8, h=30)],
            [P("C", g["1C"], w=0.9, status=R), P("D", A / "t13_upset_HE_any.png", w=1, status=R),
             P("", A / "t13_upset_HE_aligned.png", w=1, status=R)],
            [P("E", g["1E"], w=1.25, status=R), P("G", N / "Fig6.png", crop=(0, .405, 1, .93), mask=[(0, .39, .05, .44)],
                                                   w=0.75, status=RV, note="portal (preprint Fig 6c)")],
            [P("F", g["1F"], w=1, status=RG)],
        ]),
        2: ("Platform differences are gene-specific and calibratable", [
            [P("A", w=1, status=R, **dcell(0, 0)), P("B", w=1, status=R, **dcell(0, 1)), P("C", w=1, status=R, **dcell(0, 2))],
            [P("D", w=1, status=R, **dcell(2, 0)), P("E", w=1, status=R, **dcell(1, 1)), P("", w=1, status=R, **dcell(2, 2, x0=.655))],
            [P("F", w=1, status=R, **dcell(1, 0)), P("G", E / "A2_cosmx_vs_xenium.png", w=2.1, status=R)],
        ]),
        3: ("What a 1,000-gene panel resolves", [
            [P("A", E / "A1_insilico_1k.png", crop=(.80, 0, 1, 1), w=0.8, status=R),
             P("B", E / "A1_insilico_1k.png", crop=(0, 0, .255, 1), w=1, status=R),
             P("", E / "A1_insilico_1k.png", crop=(.468, 0, .78, 1), w=1.2, status=R)],
            [P("C", E / "A1_insilico_1k.png", crop=(.27, 0, .468, 1), w=0.7, h=60, status=R),
             NM("", "Optional: list of merged states (luminal ORM1+/KLK4+, seminal-vesicle, basal, PTGDS+ fibroblast) "
                    "- from results/a1/per_state_f1_logreg.csv", w=1.3, h=30)],
            [P("D", AN / "F_pbmc/figures/D_resolution_ari.png", w=1.6, status=R),
             NM("", "Schematic of the in-silico 1K subset design (19K -> 986/1,000 probes)", w=0.8, h=35)],
        ]),
        4: ("RNA-protein concordance is limited by transcript detection", [
            [P("A", E / "A3_rna_protein.png", crop=(0, 0, .32, 1), w=1, status=R),
             P("B", E / "A3_rna_protein.png", crop=(.33, 0, .66, 1), w=1, status=R),
             P("C", g["4C"], w=0.8, status=RG)],
            [P("D", g["4D"], w=1, status=RG), P("E", N / "Fig4.png", crop=(.09, .265, .48, .6), mask=[(.09, .265, .13, .305)],
                                                  w=1.4, status=RV, note="preprint Fig 4c")],
            [P("F", g["4F"], w=1, status="REPLICATED (new)")],
        ]),
        5: ("H&E morphology tracks cell composition at the scale of tissue neighborhoods", [
            [P("A", N / "Fig2.png", crop=(0, 0, .64, .165), mask=[(0, 0, .025, .02)], w=1.4, status=RV),
             P("C", N / "Fig2.png", crop=(.645, 0, 1, .335), mask=[(.645, 0, .67, .025)], w=0.6, status=RV)],
            [P("B", N / "Fig2.png", crop=(0, .17, .635, .45), mask=[(0, .165, .04, .205)], w=1.3, status=RV),
             P("D", N / "Fig2.png", crop=(.635, .335, 1, .597), mask=[(.635, .335, .675, .375)], w=0.7, status=RV,
               note="terms: VERIFY with CeMM")],
            [P("", N / "Fig2.png", crop=(0, .455, .315, .62), mask=[(0, .45, .035, .485)], w=0.9, status=RV,
               note="preprint 2d (part of C)"),
             P("E", G / "fig_cca_perm_cv.png", w=1.1, status=R)],
            [P("F", g["5F"], w=1, status=RG, h=75)],
        ]),
        6: ("Gut and lymph-node follicles share cell types but differ in antibody isotype", [
            [P("A", N / "Fig3.png", crop=(0, 0, .37, .215), mask=[(0, 0, .025, .02)], w=0.6, status=RV),
             P("B", N / "Fig3.png", crop=(.37, 0, 1, .222), mask=[(.37, 0, .42, .035)], w=1.4, status=RV)],
            [P("C", N / "Fig3.png", crop=(0, .225, .49, .56), mask=[(0, .23, .03, .255)], w=1, status=RV),
             P("D", C / "fig_C1_per_gc_composition.png", w=0.9, status=R)],
            [P("", N / "Fig3.png", crop=(0, .875, .5, 1), mask=[(0, .875, .02, .9)], w=1, status=RV, note="preprint 3i"),
             P("G", N / "Fig3.png", crop=(.515, .55, .82, .762), mask=[(.5, .55, .54, .595)], w=0.8, status=RV)],
            [P("E", C / "fig_C1_isotype_within_celltype.png", w=1, status=R)],
            [P("", C / "fig_C2b_pc_isotype_per_donor.png", w=1.1, status=R, note="whole-section PCs per donor"),
             P("F", C / "fig_C3_egress_robustness.png", crop=(0, .03, .17, .37), w=0.5, status=R,
               note="original score; full grid = Fig S2"),
             NM("", "Optional: IgG-only fraction per donor (C_gc/tables/C4_pure_igg_galt_interior.csv); "
                    "replaces preprint 3e", w=0.5, h=30)],
        ]),
        7: ("A healthy reference controls disease analyses: IBD", [
            [NM("A", "C1 design: 8 ileal cores, 6 Crohn's patients, pre/post anti-TNF (2 pairs), CosMx 6K, no matched healthy; "
                     "SAHA healthy ileum (CosMx 1K) as baseline; Northwestern cohort as replication. "
                     "Do NOT reuse preprint Fig 5a (C2 n = 52).", w=1, h=38),
             P("B", g["7B"], w=0.6, status=RG)],
            [P("C", g["7cr"], w=1, status=RG, note="naive score + healthy baseline"),
             P("D", g["7cra"], w=1, status=RG, note="composition-adjusted")],
            [P("E", B / "P9_stromal_density_and_field_enrichment.png", w=1, status=R)],
            [P("F", B / "P7_field_stats.png", crop=(.66, .07, 1, 1), w=0.55, status=R),
             P("", g["7mm"], w=1, status=RG), P("", g["7mma"], w=1, status=RG)],
        ]),
    }


# ----------------------------------------------------------------- assembly
PAGE_W, PAGE_H, MARGIN, GAP, LET = 174, 235, 3, 2, 3.5  # mm (v3: tighter gutters)
FINAL = "--final" in sys.argv  # drops status tags and the DRAFT banner


def load(p):
    im = Image.open(p["src"]).convert("RGB")
    W, H = im.size
    if p["crop"]:
        x0, y0, x1, y1 = p["crop"]
        for m in p["mask"]:  # white-out the old (lowercase / A-I) panel letter
            im.paste((255, 255, 255), (int(m[0] * W), int(m[1] * H), int(m[2] * W), int(m[3] * H)))
        im = im.crop((int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H)))
    return im


def render(num, title, rows):
    fig = plt.figure(figsize=(PAGE_W * MM, PAGE_H * MM))
    lab = f"Figure {num}" if str(num)[0] != "S" else f"Figure {num}"
    head = f"{lab}. {title}" + ("" if FINAL else "   [DRAFT]")
    long_ = len(head) > 105  # two-line header at 7 pt for long titles
    if long_:
        import textwrap
        head = "\n".join(textwrap.wrap(head, 92))
    fig.text(MARGIN / PAGE_W, 1 - (2 if long_ else 3) / PAGE_H, head, fontsize=7 if long_ else 8, weight="bold", va="top")
    usable_w = PAGE_W - 2 * MARGIN
    plan = []
    for row in rows:
        tw = sum(p["w"] for p in row)
        cw = [(usable_w - GAP * (len(row) - 1)) * p["w"] / tw for p in row]
        ims, hs = [], []
        for p, w in zip(row, cw):
            if p["src"] is None:
                ims.append(None); hs.append(p["h"])
            else:
                im = load(p); ims.append(im); hs.append(min(w * im.height / im.width, p["h"] or 95))
        plan.append((row, cw, ims, max(hs)))
    avail = PAGE_H - 10 - MARGIN - len(rows) * (LET + 1)
    s = min(1, avail / sum(r[3] for r in plan))
    if s < 1:
        print(f"  ! Figure {num}: rows scaled to {s:.2f} to fit the page; panel fonts shrink by the same factor")
    y = PAGE_H - 9
    for row, cw, ims, rh in plan:
        rh *= s
        y -= LET
        x = MARGIN
        for p, w, im in zip(row, cw, ims):
            if p["L"]:
                fig.text(x / PAGE_W, (y + 0.5) / PAGE_H, p["L"], fontsize=10, weight="bold", va="bottom")
            tag = " / ".join(t for t in (p["status"], p["note"]) if t)
            if tag and im is not None and "--tags" in sys.argv:  # lead: no carryover notes on pages
                fig.text((x + 5) / PAGE_W, (y + 0.7) / PAGE_H, f"[{tag}]", fontsize=4.5, color="0.45", va="bottom")
            ax = fig.add_axes([x / PAGE_W, (y - rh) / PAGE_H, w / PAGE_W, rh / PAGE_H])
            ax.set_axis_off()
            if im is None:
                ax.add_patch(plt.Rectangle((0, 0), 1, 1, color="0.85", transform=ax.transAxes))
                ax.text(.5, .5, textwrap.fill(f"{p['status']}: {p['note']}", int(w * 0.75)), ha="center",
                        va="center", fontsize=5.5, transform=ax.transAxes)
            else:
                px = int(w * MM * 400)  # cap embedded resolution at ~400 dpi
                if im.width > px:
                    im = im.resize((px, int(im.height * px / im.width)), Image.LANCZOS)
                ax.imshow(np.asarray(im), interpolation="lanczos")
                ax.set_aspect("equal"); ax.set_anchor("NW")
            x += w + GAP
        y -= rh + 1
    return fig


# Figure 7 / S10 (benchmark) are drawn by I_depth_benchmark/scripts/fig_benchmark_{main,supp}.py; here they only get
# the standard header (title = legend title in clean/legends.md) on a band above the unscaled vector page.
BENCH = {7: ("A same-section benchmark for predicting protein, non-panel genes and cell types in prostate",
             AN / "I_depth_benchmark/figures/benchmark_main_draft.pdf"),
         "S10": ("Benchmark detail: noise ceilings, cell types, encoders and reproducibility",
                 AN / "I_depth_benchmark/figures/benchmark_supp_draft.pdf")}
CLEAN = OUT.parent / "clean"


def bench_page(num, title, src):
    import fitz
    s = fitz.open(src)
    r, pt = s[0].rect, 72 / 25.4
    band = 7 * pt
    # header drawn by matplotlib exactly as in render() (embedded Arial, clean text layer); page = band + benchmark page
    fig = plt.figure(figsize=(r.width / 72, (r.height + band) / 72))
    fig.text(MARGIN * pt / r.width, 1 - 3 * pt / (r.height + band), f"Figure {num}. {title}", fontsize=8, weight="bold", va="top")
    tmp = OUT / "_work" / f"_hdr_{num}.pdf"
    fig.savefig(tmp); plt.close(fig)
    doc = fitz.open(tmp)
    doc[0].show_pdf_page(fitz.Rect(0, band, r.width, r.height + band), s, 0)
    doc.save(OUT / f"Figure{num}.pdf")
    tmp.unlink()


def publish(keys):
    """--final: copy figures/FigureX.pdf to clean/fig_final and render clean/fig_png/FigureX.png at 300 dpi (docx input)."""
    import fitz, shutil
    for k in keys:
        shutil.copy(OUT / f"Figure{k}.pdf", CLEAN / "fig_final" / f"Figure{k}.pdf")
        fitz.open(OUT / f"Figure{k}.pdf")[0].get_pixmap(dpi=300).save(CLEAN / "fig_png" / f"Figure{k}.png")


def module_specs():
    """each figN_v3.py / suppN_v3.py exposes spec() -> {key: (title, rows)}; key 1..6 or 'S1'..'S11' (not 7 / S10)."""
    out = {}
    for f in sorted(OUT.glob("fig*_v3.py")) + sorted(OUT.glob("supp*_v3.py")):
        out.update(importlib.import_module(f.stem).spec())
    return out


def main():
    only = [a.split("=", 1)[1] for a in sys.argv if a.startswith("--only=")]
    spec = module_specs()  # v4: modules only (legacy build_spec would re-add a Figure 7)
    if only:  # e.g. --only=3,S3 : build just these
        keys = only[0].split(",")
        spec = {k: v for k, v in spec.items() if str(k) in keys}
    for _, (t, rows) in spec.items():  # wording rule on every string we write
        for r in rows:
            for p in r:
                assert not FORBIDDEN.search(t + p["note"] + (p["src"].name if p["src"] else "")), p
    bench = [k for k in BENCH if not only or str(k) in only[0].split(",")]
    assert not set(bench) & set(spec), "module key collides with a benchmark figure"
    main_keys = [k for k in [*spec, *bench] if isinstance(k, int)]
    supp_keys = [k for k in [*spec, *bench] if not isinstance(k, int)]
    for n in main_keys + supp_keys:
        if n in BENCH:
            bench_page(n, *BENCH[n])
            continue
        t, rows = spec[n]
        fig = render(n, t, rows)
        fig.savefig(OUT / f"Figure{n}.pdf", dpi=300)
        plt.close(fig)
    if not only:
        import fitz
        for name, keys in [("SAHA_CellResource_Figures_draft.pdf", main_keys), ("SAHA_CellResource_SuppFigures_draft.pdf", supp_keys)]:
            doc = fitz.open()
            for k in sorted(keys, key=lambda k: (0, k) if isinstance(k, int) else (1, int(k[1:]))):
                doc.insert_pdf(fitz.open(OUT / f"Figure{k}.pdf"))
            if len(doc):
                doc.save(OUT / name)
    import fitz  # self-check: no forbidden word in any output text layer
    for f in [*OUT.glob("Figure*.pdf"), *PAN.glob("*.png")]:
        if f.suffix == ".pdf":
            txt = "".join(pg.get_text() for pg in fitz.open(f))
            assert not FORBIDDEN.search(txt), f
        assert not FORBIDDEN.search(f.name), f
    if FINAL:
        publish(main_keys + supp_keys)
    print("built", [f"Figure{n}.pdf" for n in main_keys + supp_keys], "panels:", len(list(PAN.glob('*.png'))))


if __name__ == "__main__":
    main()

"""Figures for P5/P6/P8 (axis z), P7 (fields, maps), P9 (crypt-niche by cell type)."""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ifng_core as core

B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T, F = f"{B}/tables", f"{B}/figures"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                     "pdf.fonttype": 42, "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
SCOL = {"Healthy": "#009E73", "Non-inflamed": "#56B4E9", "Inflamed": "#D55E00", "IBD": "#9B2226"}
GROUPS = [  # (label, dataset, subset, geneset, state)
    ("C2 CosMx6K H", "C2_CosMx6K", "all", "full", "Healthy"),
    ("C2 CosMx6K NI", "C2_CosMx6K", "all", "full", "Non-inflamed"),
    ("C2 CosMx6K INF", "C2_CosMx6K", "all", "full", "Inflamed"),
    ("C2 Xenium5K H", "C2_Xenium5K", "all", "full", "Healthy"),
    ("C2 Xenium5K NI", "C2_Xenium5K", "all", "full", "Non-inflamed"),
    ("C2 Xenium5K INF", "C2_Xenium5K", "all", "full", "Inflamed"),
    ("C2 CosMx1K NI*", "C2_CosMx1K", "all", "shared1k", "Non-inflamed"),
    ("C2 CosMx1K INF*", "C2_CosMx1K", "all", "shared1k", "Inflamed"),
    ("C1 IBD (v1 subsample)", "C1_CosMx6K", "nature", "full", "IBD"),
    ("C1 IBD (all cells)", "C1_CosMx6K", "all", "full", "IBD"),
    ("C1 IBD (all cells)*", "C1_CosMx6K", "all", "shared1k", "IBD"),
    ("SAHA healthy ileum*", "SAHA_H_CosMx1K", "all", "shared1k", "Healthy"),
]


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{F}/{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------- P5/P6/P8 forest ----------------
d = pd.read_csv(f"{T}/field_axes_per_section.csv")
d = d[d.kind.str.startswith("axis")]
covs = ["pan", "pan+composition"]
fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), sharey=True)
for j, cov in enumerate(covs):
    for i, anc in enumerate(["MMP9", "CRYPT"]):
        ax = axes[i, j]
        for k, (lab, ds, sub, gs, st) in enumerate(GROUPS):
            g = d[(d.dataset == ds) & (d.subset == sub) & (d.geneset == gs) & (d.state == st) &
                  (d.covars == cov) & (d.anchor == anc)]
            z = g.z_partial.values
            ax.scatter(z, np.full(len(z), k) + np.random.default_rng(k).uniform(-.15, .15, len(z)),
                       s=12, color=SCOL[st], alpha=.8, lw=0)
            Z = core.stouffer(z)
            ax.scatter([Z], [k], marker="D", s=30, color="k", zorder=3)
            ax.text(ax.get_xlim()[1] if False else 1.0, k, f" Z={Z:+.1f} (n={len(z)})", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=6)
        ax.axvline(0, color="grey", lw=.6)
        ax.set_yticks(range(len(GROUPS))); ax.set_yticklabels([g[0] for g in GROUPS])
        ax.invert_yaxis()
        ax.set_title(f"{'MMP9 (recruitment)' if anc == 'MMP9' else 'Crypt niche (exclusion)'}  |  covariates: {cov}", fontsize=8)
        ax.set_xlabel("per-section z (dots) and Stouffer Z (diamond)")
fig.text(0.01, 0.005, "* shared 1K/6K gene set (IFN-g 9/16 genes; crypt niche BMP2+BMP4+RSPO3). Others: full preprint gene sets. "
         "C2 H, NI and the CosMx6K/Xenium5K INF groups are 1, 1 and 2 patients.", fontsize=6)
fig.tight_layout(rect=(0, 0.02, 0.93, 1))
save(fig, "P5_P6_P8_axes_forest")

# null vs observed (why z<0 while r>0)
g = d[(d.covars == "pan") & (d.anchor == "CRYPT") &
      (((d.geneset == "full") & ~d.dataset.str.contains("1K")) | ((d.geneset == "shared1k") & d.dataset.str.contains("1K")))
      & (d.subset == "all")]
fig, ax = plt.subplots(figsize=(3.6, 3.4))
for st, h in g.groupby("state"):
    ax.scatter(h.null_mu, h.partial_r_real, s=14, color=SCOL[st], label=st)
ax.plot([-.1, 1], [-.1, 1], "k--", lw=.6)
ax.axhline(0, color="grey", lw=.5)
ax.set_xlabel("permutation-null mean partial r\n(IFN-g weights shuffled across cells)")
ax.set_ylabel("observed partial r (crypt niche vs IFN-g field)")
ax.set_title("Crypt-niche axis, all sections\nz<0 = below the diagonal, not r<0", fontsize=8)
ax.legend(fontsize=6, frameon=False)
save(fig, "P8_null_vs_observed_crypt")

# ---------------- P7 fields ----------------
fs = pd.read_csv(f"{T}/fields_per_section.csv"); ff = pd.read_csv(f"{T}/fields_per_field.csv")
fs, ff = fs[fs.q == 0.95], ff[ff.q == 0.95]
FG = [("C2 CosMx6K", "C2_CosMx6K"), ("C2 Xenium5K", "C2_Xenium5K"), ("C2 CosMx1K", "C2_CosMx1K"),
      ("C1 CosMx6K", "C1_CosMx6K"), ("SAHA H CosMx1K", "SAHA_H_CosMx1K")]
order = [(l, ds, st) for l, ds in FG for st in ["Healthy", "Non-inflamed", "Inflamed", "IBD"]
         if ((fs.dataset == ds) & (fs.state == st)).any()]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
for k, (l, ds, st) in enumerate(order):
    a_ = ff[(ff.dataset == ds) & (ff.state == st)].area_um2
    axes[0].boxplot([np.log10(a_)] if len(a_) else [[np.nan]], positions=[k], widths=.6, showfliers=False)
    axes[0].scatter(np.full(len(a_), k) + np.random.default_rng(k).uniform(-.2, .2, len(a_)), np.log10(a_), s=3,
                    color=SCOL[st], alpha=.6)
    s_ = fs[(fs.dataset == ds) & (fs.state == st)]
    axes[1].scatter(np.full(len(s_), k), s_.fields_per_mm2, color=SCOL[st], s=14)
    axes[2].scatter(np.full(len(s_), k), 100 * s_.frac_tissue_in_field, color=SCOL[st], s=14)
labels = [f"{l} {st[:3] if st != 'Non-inflamed' else 'NI'}\n(sec={((fs.dataset == ds) & (fs.state == st)).sum()})" for l, ds, st in order]
for ax, yl in zip(axes, ["log10 field area (um^2)", "fields per mm^2 tissue", "% tissue in IFN-g field"]):
    ax.set_xticks(range(len(order))); ax.set_xticklabels(labels, rotation=70, fontsize=6); ax.set_ylabel(yl)
fig.suptitle("IFN-g field regions: local mean IFN-g score > 95th pct of panel-matched healthy reference; "
             "8-connected, >= 2,500 um^2", fontsize=8)
fig.tight_layout()
save(fig, "P7_field_stats")

# maps
MAPS = [("C2_CosMx6K", "cosmx_c1_1", "full", "C2 H (I0400) CosMx6K"),
        ("C2_CosMx6K", "cosmx_c1_2", "full", "C2 NI (I0355) CosMx6K"),
        ("C2_CosMx6K", "cosmx_c1_4", "full", "C2 INF (I0387) CosMx6K"),
        ("C2_CosMx1K", "c2_1k_10", "shared1k", "C2 INF (I0321 rectum) CosMx1K"),
        ("C1_CosMx6K", "IBD_A1_5", "full", "C1 IBD_A1_5 CosMx6K"),
        ("SAHA_H_CosMx1K", "ILE_A1_3_SJ01", "shared1k", "SAHA healthy ILE_A1_3 (SJ01)")]
fig, axes = plt.subplots(2, len(MAPS), figsize=(3.0 * len(MAPS), 6.2))
for j, (ds, sec, gs, title) in enumerate(MAPS):
    cells = pd.read_parquet(f"{B}/cache/{ds}.parquet", filters=[("section", "==", sec)])
    S = core.Section(cells, sec)
    G = core.GENESETS[gs]
    s = np.where(S.mask, S.field(G["IFNG"]) / np.maximum(S.density, 1e-9), np.nan)
    c = np.where(S.mask, S.field(G["CRYPT"]) / np.maximum(S.density, 1e-9), np.nan)
    thr = fs[(fs.dataset == ds) & (fs.section == sec)].threshold.iloc[0]
    fm = S.mask & (s > thr)
    lab, n = ndimage.label(fm, structure=np.ones((3, 3)))
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    fm = np.isin(lab, np.where(sizes >= 4)[0] + 1)
    ext = [S.origin[0], S.origin[0] + S.shape[1] * core.PIX_UM, S.origin[1] + S.shape[0] * core.PIX_UM, S.origin[1]]
    for i, (arr, cm, lab_) in enumerate([(s, "magma", "IFN-g score / cell"), (c, "viridis", "crypt-niche score / cell")]):
        ax = axes[i, j]
        # ponytail: pixel coordinates for both layers so image and contour cannot misalign
        im = ax.imshow(arr, cmap=cm, vmin=np.nanpercentile(arr, 1), vmax=np.nanpercentile(arr, 99))
        ax.contour(fm.astype(float), levels=[.5], colors="cyan", linewidths=.6)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
        plt.colorbar(im, ax=ax, fraction=.04).set_label(lab_, fontsize=6)
        if i == 0:
            ax.set_title(f"{title}\n{n and int((sizes >= 4).sum())} fields, {100 * fm.sum() / S.mask.sum():.0f}% tissue", fontsize=7)
    axes[1, j].plot([8, 8 + 1000 / core.PIX_UM], [S.shape[0] - 8] * 2, color="w", lw=2)
fig.text(0.01, 0.01, "cyan = IFN-g field outline (P7 definition); white bar = 1 mm; 25 um grid, 75 um Gaussian", fontsize=7)
fig.tight_layout(rect=(0, 0.02, 1, 1))
save(fig, "P7_field_maps")

# ---------------- P9 ----------------
ct = pd.read_csv(f"{T}/crypt_by_celltype.csv")
ct["grp"] = ct.dataset + " | " + ct.state
piv = ct.pivot_table(index="label", columns="grp", values="share_of_crypt_signal").fillna(0)
piv = piv.loc[piv.max(1) > 0.02]
fig, ax = plt.subplots(figsize=(7, 0.28 * len(piv) + 1.5))
im = ax.imshow(piv.values, cmap="Greens", aspect="auto", vmin=0, vmax=.4)
ax.set_yticks(range(len(piv))); ax.set_yticklabels(piv.index, fontsize=6)
ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(piv.columns, rotation=70, ha="right", fontsize=6)
for (r, c_), v in np.ndenumerate(piv.values):
    if v > .02:
        ax.text(c_, r, f"{100 * v:.0f}", ha="center", va="center", fontsize=5)
plt.colorbar(im, ax=ax).set_label("share of crypt-niche composite signal")
ax.set_title("Who carries BMP2+BMP4+GREM1+RSPO3 (1K panels: no GREM1)", fontsize=8)
save(fig, "P9_crypt_signal_by_celltype")

dd = pd.read_csv(f"{T}/stromal_density_distance.csv")
keep = ["ALL_MESENCHYMAL", "CRYPT_PROGRAM_POS_MES", "Fibroblast", "Inflammatory fibroblast", "Inf_Fibroblast",
        "WNT2B+ fibroblast", "WNT5B+ fibroblast", "Myofibroblast", "Smooth_Muscle", "Smooth muscle", "Pericyte"]
dsets = ["C2_CosMx6K", "C2_Xenium5K", "C2_CosMx1K", "C1_CosMx6K", "SAHA_H_CosMx1K"]
fig, axes = plt.subplots(2, len(dsets), figsize=(3.2 * len(dsets), 6.5))
for j, ds in enumerate(dsets):
    q = dd[(dd.dataset == ds) & dd.label.isin(keep)]
    labs = [l for l in keep if l in set(q.label)]
    for i, (col, yl, log) in enumerate([("density_per_mm2", "cells per mm^2 tissue", True),
                                        ("field_enrichment", "frac in field / frac of all cells in field", True)]):
        ax = axes[i, j]
        sts = [s for s in ["Healthy", "Non-inflamed", "Inflamed", "IBD"] if s in set(q.state)]
        for k, l in enumerate(labs):
            for m, st in enumerate(sts):
                v = q[(q.label == l) & (q.state == st)][col]
                x = k + (m - (len(sts) - 1) / 2) * 0.22
                ax.scatter(np.full(len(v), x), v, s=8, color=SCOL[st], label=st if k == 0 else None)
        if log: ax.set_yscale("log")
        if i == 1: ax.axhline(1, color="grey", lw=.6, ls="--")
        ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, rotation=70, ha="right", fontsize=6)
        ax.set_ylabel(yl, fontsize=7)
        if i == 0: ax.set_title(ds, fontsize=8); ax.legend(fontsize=5, frameon=False)
fig.tight_layout()
save(fig, "P9_stromal_density_and_field_enrichment")
print("figures written")

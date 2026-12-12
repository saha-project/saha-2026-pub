"""P10: residual cohort / platform structure in the joint scANVI embedding
(X_scANVI_c1heavy, IBD_cohort_comp/outputs/adata_c1heavy_meta.h5ad).

Per cell: k=30 nearest neighbours in the 30-d latent space.
  * cohort mixing: fraction of neighbours from the other cohort (C1 SAHA vs C2 Dulai),
    divided by the fraction expected under perfect mixing within that cell type
    (= share of the other cohort among cells of the same ct_major). 1 = perfect, 0 = none.
  * platform mixing (C2 only): same for CosMx vs Xenium.
  * iLISI (inverse Simpson of neighbour cohort labels; 1 = no mixing, 2 = perfect for 2 groups).
Outputs: tables/mixing_per_celltype.csv, figures/P10_mixing.{png,pdf}, figures/P10_umap_by_cohort.png
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import os
import numpy as np
import pandas as pd
import anndata as ad
from sklearn.neighbors import NearestNeighbors
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
META = f"{SAHA_DATA_DIR}/2025_SAHA/Analysis/IBD_cohort_comp/outputs/adata_c1heavy_meta.h5ad"
K = 30

a = ad.read_h5ad(META, backed="r")
o = a.obs[["ct_major", "platform", "dataset"]].astype(str).copy()
Z = np.asarray(a.obsm["X_scANVI_c1heavy"])
a.file.close()
o["cohort"] = np.where(o.dataset == "cosmx_c2", "C1 (SAHA IBD)", "C2 (Dulai)")  # code 'c2' = manuscript C1
idx = NearestNeighbors(n_neighbors=K + 1).fit(Z).kneighbors(Z, return_distance=False)[:, 1:]

rows = []
for grp, label, subset in [("cohort", "cohort", np.ones(len(o), bool)),
                           ("platform_C2", "platform", (o.cohort == "C2 (Dulai)").values)]:
    lab = o[label].values
    nb = lab[idx]
    other = (nb != lab[:, None]).mean(1)
    for ct in sorted(o.ct_major.unique()):
        m = subset & (o.ct_major.values == ct)
        if m.sum() < 50:
            continue
        for g in np.unique(lab[m]):
            mm = m & (lab == g)
            exp_other = 1 - (lab[m] == g).mean()
            obs_other = other[mm].mean()
            # iLISI on all neighbours (both groups) for these cells
            p = np.stack([(nb[mm] == u).mean(1) for u in np.unique(lab[m])], 1)
            rows.append(dict(metric=grp, ct_major=ct, group=g, n_cells=int(mm.sum()),
                             obs_frac_other=obs_other, exp_frac_other=exp_other,
                             mixing_ratio=obs_other / exp_other if exp_other > 0 else np.nan,
                             iLISI=float(np.mean(1 / (p ** 2).sum(1)))))
df = pd.DataFrame(rows)
df.to_csv(f"{B}/tables/mixing_per_celltype.csv", index=False)
print(df.round(3).to_string(index=False))

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                     "pdf.fonttype": 42, "font.size": 8})
fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
for ax, met in zip(axes, ["cohort", "platform_C2"]):
    d = df[df.metric == met].pivot(index="ct_major", columns="group", values="mixing_ratio")
    d.plot.barh(ax=ax, width=0.8, color=["#0072B2", "#E69F00"])
    ax.axvline(1, color="k", lw=0.6, ls="--")
    ax.set_xlabel("kNN mixing ratio (obs / expected other-group neighbours)")
    ax.set_title({"cohort": "Cohort (C1 vs C2)", "platform_C2": "Platform within C2"})
    ax.legend(fontsize=6, frameon=False)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"{B}/figures/P10_mixing.{ext}", dpi=300)

# UMAP on a 60k subsample, split by cohort
import umap
rng = np.random.default_rng(0)
s = rng.choice(len(o), min(60000, len(o)), replace=False)
emb = umap.UMAP(random_state=0, n_neighbors=30).fit_transform(Z[s])
cts = sorted(o.ct_major.unique()); cmap = plt.get_cmap("tab10")
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
for ax, (title, m) in zip(axes, [("all cells, by cohort", None), ("C1 (SAHA IBD)", "C1 (SAHA IBD)"),
                                 ("C2 (Dulai)", "C2 (Dulai)")]):
    oo = o.iloc[s]
    if m is None:
        for c, col in [("C2 (Dulai)", "#E69F00"), ("C1 (SAHA IBD)", "#0072B2")]:
            k = (oo.cohort == c).values
            ax.scatter(emb[k, 0], emb[k, 1], s=0.3, c=col, label=c, rasterized=True)
        ax.legend(markerscale=10, fontsize=6, frameon=False)
    else:
        k = (oo.cohort == m).values
        ax.scatter(emb[~k, 0], emb[~k, 1], s=0.3, c="#dddddd", rasterized=True)
        for i, ct in enumerate(cts):
            kk = k & (oo.ct_major == ct).values
            ax.scatter(emb[kk, 0], emb[kk, 1], s=0.3, color=cmap(i), label=ct, rasterized=True)
        if m == "C2 (Dulai)":
            ax.legend(markerscale=10, fontsize=6, frameon=False, loc="center left", bbox_to_anchor=(1, .5))
    ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"{B}/figures/P10_umap_by_cohort.{ext}", dpi=300)

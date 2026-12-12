#!/usr/bin/env python3
"""
Reproduce the Apr-7 "fullscale_3way_scanvi_platform" integration (IBD_integration
outputs/figures/fullscale_3way_scanvi_platform_by_*.png) and SAVE the embedding.

Original script was not kept. Recipe reconstructed from
IBD_integration/scripts/02_smoketest_pipeline.py (same figure style/titles,
same-day sibling output adata_fullscale_preprocessed.h5ad):
  - input: outputs/adata_fullscale_preprocessed.h5ad (602,196 cells x 2,551 shared genes,
    layers['counts'] = raw counts)
  - scVI: setup_anndata(layer='counts', batch_key='platform',
          categorical_covariate_keys=['dataset']), n_latent=10 (defaults), max_epochs=50
  - scANVI: SCANVI.from_scvi_model(labels_key='ct_major', unlabeled_category='Unknown'),
            max_epochs=20
  - trained on ALL 602K cells ("fullscale"); UMAP computed only on the 3-way
    stratified subsample (sc.pp.neighbors n_neighbors=15, sc.tl.umap random_state=42)
3-way stratified subsample: 18,000 cells per dataset, proportional within each
dataset across sample x ct_major strata.

Run:  python run_3way_scanvi_platform.py
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import os, time, shutil, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, scanpy as sc, anndata as ad, scvi, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors

SEED = 42
N_PER_DATASET = 18_000
SRC = (f"{SAHA_DATA_DIR}/2025_SAHA/Analysis/"
       "IBD_integration/outputs/adata_fullscale_preprocessed.h5ad")
OUT = os.path.dirname(os.path.abspath(__file__))
PANEL_COPY = (f"{SAHA_DATA_DIR}/SAHA/05_Manuscripts/"
              "2026_Cell_Resource/figures/panels/v3_IBD_umap3way_coords.parquet")
COHORT = {"cosmx_c1": "cohort 2", "xenium_c1": "cohort 2", "cosmx_c2": "cohort 1"}
PLATFORM = {"cosmx": "CosMx 6K", "xenium": "Xenium 5K"}   # 6,175-probe CosMx 6K; 5K Xenium

scvi.settings.seed = SEED
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
t0 = time.time()
log = lambda m: print(f"[{time.time()-t0:7.0f}s] {m}", flush=True)
log(f"scvi {scvi.__version__}, torch {torch.__version__}, mps={torch.backends.mps.is_available()}")

adata = sc.read_h5ad(SRC)
log(f"loaded {adata.shape}")

# ── train on all cells ─────────────────────────────────────────────────────────
scvi.model.SCVI.setup_anndata(adata, layer="counts", batch_key="platform",
                              categorical_covariate_keys=["dataset"])
m = scvi.model.SCVI(adata, n_latent=10)
m.train(max_epochs=50)
log("scVI done")
sv = scvi.model.SCANVI.from_scvi_model(m, labels_key="ct_major", unlabeled_category="Unknown")
sv.train(max_epochs=20)
log("scANVI done")
Z = sv.get_latent_representation()
pd.DataFrame(Z.astype(np.float32), index=adata.obs_names,
             columns=[f"scANVI_{i+1}" for i in range(Z.shape[1])]) \
  .rename_axis("cell_id").reset_index() \
  .to_parquet(f"{OUT}/X_scANVI_platform_full602k.parquet", index=False)

# ── 3-way stratified subsample ─────────────────────────────────────────────────
obs = adata.obs[["dataset", "platform", "ct_major", "sample"]].astype(str)
picked = []
for ds, g in obs.groupby("dataset"):
    frac = min(1.0, N_PER_DATASET / len(g))
    picked.append(g.groupby(["sample", "ct_major"], group_keys=False)
                   .sample(frac=frac, random_state=SEED))
sub_names = pd.concat(picked).index
sub = ad.AnnData(obs=adata.obs.loc[sub_names].copy())
sub.obsm["X_scANVI"] = Z[adata.obs_names.get_indexer(sub_names)]
log(f"subsample {sub.n_obs} cells:\n{sub.obs['dataset'].value_counts().to_string()}")
del adata, m, sv

sc.pp.neighbors(sub, use_rep="X_scANVI", n_neighbors=15, random_state=SEED)
sc.tl.umap(sub, random_state=SEED)
log("UMAP done")

# ── save ───────────────────────────────────────────────────────────────────────
o = sub.obs
coords = pd.DataFrame({
    "cell_id": sub.obs_names, "UMAP1": sub.obsm["X_umap"][:, 0], "UMAP2": sub.obsm["X_umap"][:, 1],
    "dataset": o["dataset"].astype(str).values,
    "cohort": o["dataset"].astype(str).map(COHORT).values,
    "platform": o["platform"].astype(str).map(PLATFORM).values,
    "ct_major": o["ct_major"].astype(str).values, "sample": o["sample"].astype(str).values})
assert coords.notna().all().all()
coords.to_parquet(f"{OUT}/umap3way_coords.parquet", index=False)
pd.DataFrame(sub.obsm["X_scANVI"], columns=[f"scANVI_{i+1}" for i in range(10)]) \
  .assign(cell_id=sub.obs_names.values).to_parquet(f"{OUT}/X_scANVI_3way.parquet", index=False)
os.makedirs(os.path.dirname(PANEL_COPY), exist_ok=True)
shutil.copy2(f"{OUT}/umap3way_coords.parquet", PANEL_COPY)

for col in ["dataset", "ct_major"]:
    fig, ax = plt.subplots(figsize=(10, 8))
    sc.pl.umap(sub, color=col, ax=ax, show=False,
               title=f"scanvi_platform — {col} (3-way strat {sub.n_obs} cells, repro)")
    fig.savefig(f"{OUT}/umap3way_by_{col}.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ── kNN mixing: fraction of 30 NN (in X_scANVI) from same platform ─────────────
plat = coords["platform"].values
_, idx = NearestNeighbors(n_neighbors=31).fit(sub.obsm["X_scANVI"]).kneighbors(sub.obsm["X_scANVI"])
same = (plat[idx[:, 1:]] == plat[:, None]).mean(1)
mix = pd.DataFrame({"platform": plat, "same_platform_frac": same}).groupby("platform") \
        .same_platform_frac.mean().to_frame("observed")
mix["expected_if_random"] = pd.Series(plat).value_counts(normalize=True)
mix.to_csv(f"{OUT}/knn30_platform_mixing.csv")
log(f"kNN-30 same-platform fraction:\n{mix.to_string()}")
log("done")

#!/usr/bin/env python3
"""Seed sweep of the Apr-7 3-way scANVI(platform) recipe, trained on the 3-way
stratified subsample (not 602k). One seed per slurm array task.

Recipe (see ../run_3way_scanvi_platform.py): scVI batch_key=platform,
covariate=dataset, n_latent=10, 50 ep -> scANVI labels=ct_major (Unknown
unlabeled), 20 ep -> neighbors 15 -> UMAP.
Outputs per seed: coords_seed{S}.parquet, latent_seed{S}.parquet, mix_seed{S}.csv
Usage: python run_seed.py SRC OUTDIR SEED
"""
import sys, os, time
import numpy as np, pandas as pd, scanpy as sc, anndata as ad, scvi, torch
from sklearn.neighbors import NearestNeighbors

SRC, OUT, SEED = sys.argv[1], sys.argv[2], int(sys.argv[3])
N_PER_DATASET = 18_000
SUB_SEED = 42  # same cells for every seed; only training/UMAP seed varies
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
log = lambda m: print(f"[{time.time()-t0:6.0f}s] seed{SEED} {m}", flush=True)
scvi.settings.seed = SEED
log(f"scvi {scvi.__version__} torch {torch.__version__} cuda={torch.cuda.is_available()}")

# ponytail: read only obs/var/counts — uns holds a 'null'-encoded key that anndata 0.11 can't read
import h5py
from anndata.experimental import read_elem
with h5py.File(SRC, "r") as f:
    a = ad.AnnData(X=None, obs=read_elem(f["obs"]), var=read_elem(f["var"]))
    a.layers["counts"] = read_elem(f["layers/counts"])
obs = a.obs[["dataset", "platform", "ct_major", "sample"]].astype(str)
picked = []
for ds, g in obs.groupby("dataset"):
    frac = min(1.0, N_PER_DATASET / len(g))
    picked.append(g.groupby(["sample", "ct_major"], group_keys=False)
                   .sample(frac=frac, random_state=SUB_SEED))
names = pd.concat(picked).index
sub = a[a.obs_names.isin(names)].copy()
del a
log(f"subsample {sub.shape}\n{sub.obs['dataset'].value_counts().to_string()}")

scvi.model.SCVI.setup_anndata(sub, layer="counts", batch_key="platform",
                              categorical_covariate_keys=["dataset"])
m = scvi.model.SCVI(sub, n_latent=10)
m.train(max_epochs=50)
sv = scvi.model.SCANVI.from_scvi_model(m, labels_key="ct_major", unlabeled_category="Unknown")
sv.train(max_epochs=20)
Z = sv.get_latent_representation()
sub.obsm["X_scANVI"] = Z
log("trained")

sc.pp.neighbors(sub, use_rep="X_scANVI", n_neighbors=15, random_state=SEED)
sc.tl.umap(sub, random_state=SEED)

o = sub.obs
pd.DataFrame({"cell_id": sub.obs_names, "UMAP1": sub.obsm["X_umap"][:, 0],
              "UMAP2": sub.obsm["X_umap"][:, 1], "dataset": o["dataset"].astype(str).values,
              "platform": o["platform"].astype(str).values,
              "ct_major": o["ct_major"].astype(str).values,
              "sample": o["sample"].astype(str).values}
             ).to_parquet(f"{OUT}/coords_seed{SEED}.parquet", index=False)
pd.DataFrame(Z.astype(np.float32), columns=[f"scANVI_{i+1}" for i in range(Z.shape[1])]) \
  .assign(cell_id=sub.obs_names.values).to_parquet(f"{OUT}/latent_seed{SEED}.parquet", index=False)

# kNN-30 same-platform / same-dataset fraction in latent space
_, idx = NearestNeighbors(n_neighbors=31).fit(Z).kneighbors(Z)
rows = []
for key in ["platform", "dataset"]:
    v = o[key].astype(str).values
    same = (v[idx[:, 1:]] == v[:, None]).mean(1)
    exp = pd.Series(v).value_counts(normalize=True)
    for g in np.unique(v):
        rows.append(dict(seed=SEED, key=key, group=g, observed=same[v == g].mean(),
                         expected_if_random=exp[g]))
mix = pd.DataFrame(rows)
mix.to_csv(f"{OUT}/mix_seed{SEED}.csv", index=False)
log(f"\n{mix.to_string(index=False)}")
log("done")

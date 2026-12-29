#!/usr/bin/env python
"""Marker tables for the 19K reference clusters (res 2.0) so they can be curated into
cell types/states by hand. Output feeds 01c_reference_types.py (the curated map)."""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import importlib.util
from pathlib import Path
import numpy as np, pandas as pd, scanpy as sc
W = Path(f"{SAHA_DATA_DIR}/analysis/E_pros_depth")
spec = importlib.util.spec_from_file_location("a1", W / "scripts/01_insilico_1k.py")
a1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(a1)
OUT = W / "out/a1"
a = a1.load()
cl = pd.read_parquet(OUT / "cell_labels.parquet")
a = a[cl.index].copy()
a = a[:, a.var["kind"].astype(str) == "target"].copy()
sc.pp.normalize_total(a); sc.pp.log1p(a)
for col in ["leiden_19K_r2.0", "leiden_19K_r1.0"]:
    a.obs["c"] = pd.Categorical(cl[col].astype(str).values)
    rng = np.random.default_rng(0)
    idx = np.concatenate([rng.permutation(np.where(a.obs.c.values == g)[0])[:4000]
                          for g in a.obs.c.cat.categories])   # <=4000 per cluster
    sub = a[np.sort(idx)].copy()
    sub = sub[sub.obs.c.map(sub.obs.c.value_counts()) >= 3].copy()
    sub.obs["c"] = sub.obs.c.cat.remove_unused_categories()
    sc.tl.rank_genes_groups(sub, "c", method="wilcoxon", n_genes=20)
    nm = sub.uns["rank_genes_groups"]["names"]
    top = pd.DataFrame({g: list(nm[g]) for g in nm.dtype.names})
    top.T.to_csv(OUT / f"top_de_{col}.csv")
    allm = sorted({m for ms in a1.MARKERS.values() for m in ms if m in a.var_names})
    mean = pd.DataFrame(a[:, allm].X.toarray(), columns=allm).groupby(a.obs.c.values).mean()
    mean.insert(0, "n", a.obs.c.value_counts().reindex(mean.index).values)
    mean.insert(1, "frac_A2", pd.crosstab(a.obs.c, a.obs.slide, normalize="index").reindex(mean.index)["A2"].values)
    mean.insert(2, "median_nCount", a.obs.groupby("c").nCount_RNA.median().reindex(mean.index).values)
    mean.to_csv(OUT / f"marker_means_{col}.csv")
print("done")

"""Step 2: expression for the benchmark cells (read-only on sources).
rna.h5ad     all 386,446 cells x WTx genes, raw counts (sparse), obs = out/cells.parquet
protein.h5ad matched cells only (rows aligned to their RNA cell), 64 protein mean intensities
Also reports the pair ids missing from the label table.
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import anndata as ad, numpy as np, pandas as pd, scipy.sparse as sp
EX = f"{SAHA_DATA_DIR}/release_v2/export"
E = f"{SAHA_DATA_DIR}/analysis/E_pros_depth/out"
O = f"{SAHA_DATA_DIR}/analysis/I_depth_benchmark/out"
cells = pd.read_parquet(f"{O}/cells.parquet")
R, P = [], []
for s in ["A2", "A3"]:
    r = ad.read_zarr(f"{EX}/SAHA_CosMx_PROS_{s}.zarr/tables/rna")
    p = ad.read_zarr(f"{EX}/SAHA_CosMx_PROS_{s}.zarr/tables/protein")
    r.obs_names = [f"{s}_{i}" for i in r.obs["cell"].astype(str)]
    pairs = pd.read_parquet(f"{E}/a3/{s}_matched_pairs_3um.parquet")
    miss = pairs[~pairs.rna_cell.isin(cells.index)]
    print(s, "rna cells", r.n_obs, "| in cell table", r.obs_names.isin(cells.index).sum(),
          "| pairs", len(pairs), "| pair ids missing from table", len(miss), "| of which in rna table", miss.rna_cell.isin(r.obs_names).sum())
    keep = r.obs_names.isin(cells.index)
    r = r[keep].copy()
    r.X = sp.csr_matrix(r.X)
    r.obs = cells.reindex(r.obs_names)
    r.obsm = {}; r.uns = {}
    R.append(r)
    m = cells[(cells.slide == s) & cells.has_protein_match].copy()
    m = m[m.prt_index.lt(p.n_obs)]
    X = np.asarray(p.X[m.prt_index.astype(int).values].todense()) if sp.issparse(p.X) else np.asarray(p.X[m.prt_index.astype(int).values])
    pa = ad.AnnData(X=X.astype(np.float32), obs=m, var=pd.DataFrame(index=p.var_names.astype(str)))
    pa.var["kind"] = p.var["kind"].values if "kind" in p.var else ""
    P.append(pa)
    print(s, "protein features", p.n_vars, list(p.var_names[:8]), "| matched rows", pa.n_obs)
rna = ad.concat(R, merge="same"); prot = ad.concat(P, merge="same")
assert rna.n_obs == len(cells), (rna.n_obs, len(cells))
rna.write_h5ad(f"{O}/rna.h5ad", compression="gzip")
prot.write_h5ad(f"{O}/protein.h5ad", compression="gzip")
print("rna", rna.shape, "nnz", rna.X.nnz, "| protein", prot.shape)

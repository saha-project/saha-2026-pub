"""Healthy-reference per-cell spatial extract for the replicability analysis (runs on Cayuga, read-only on release stores).

usage: python 00_extract_healthy_cayuga.py <store_list.tsv> <shared_genes.csv> <outdir> [task_index]
Per non-IBD store writes sp_<sample>.parquet: sample_id, donor_core, x_um, y_um, cell_type_broad, raw counts on shared genes.
Same per-cell floor as 01_extract.py (>=5 total gene counts) and CosMx qc_pass.
"""
import sys, re, numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp

CTRL = re.compile(r"^(Negative|NegPrb|SystemControl|NegControl|UnassignedCodeword|BLANK|Deprecated|Intergenic|falsecode)", re.I)
lst = pd.read_csv(sys.argv[1], sep="\t")
lst = lst[~lst.sample_id.str.contains("IBD")]
genes = pd.read_csv(sys.argv[2]).gene.tolist()
out = sys.argv[3]
if len(sys.argv) > 4:
    lst = lst.iloc[[int(sys.argv[4])]]
for row in lst.itertuples():
    a = ad.read_zarr(row.zarr_path + "/tables/table")
    X = sp.csr_matrix(a.layers["raw"] if "raw" in a.layers else a.X)
    allg = [g for g in a.var_names if not CTRL.match(g)]
    tot = np.asarray(X[:, a.var_names.get_indexer(allg)].sum(1)).ravel()
    keep = tot >= 5
    if "qc_pass" in a.obs:
        keep &= a.obs.qc_pass.astype(bool).to_numpy()
    xy = np.asarray(a.obsm["spatial"], float)
    if row.platform == "cosmx" and "CenterX_global_px" in a.obs and np.allclose(xy[:100, 0], a.obs.CenterX_global_px.to_numpy(float)[:100]):
        xy = xy * 0.12028  # CosMx global px -> um; median NN printed below as a check
    g = [x for x in genes if x in a.var_names]
    df = pd.DataFrame(X[:, a.var_names.get_indexer(g)].toarray().astype(np.float32), columns=g)
    df.insert(0, "cell_type_broad", a.obs["cell_type_broad"].astype(str).to_numpy() if "cell_type_broad" in a.obs else "NA")
    df.insert(0, "y_um", xy[:, 1]); df.insert(0, "x_um", xy[:, 0])
    df.insert(0, "donor_core", a.obs["donor_core"].astype(str).to_numpy())
    df.insert(0, "sample_id", row.sample_id)
    df = df[keep].reset_index(drop=True)
    # sanity: median nearest-neighbour distance should be ~8-15 um if units are microns
    from scipy.spatial import cKDTree
    s = df[["x_um", "y_um"]].to_numpy()
    d, _ = cKDTree(s).query(s, k=2)
    print(row.sample_id, row.platform, len(df), "genes", len(g), "spatial range", np.ptp(xy, 0).round(0),
          "median NN um", np.median(d[:, 1]).round(1), flush=True)
    df.to_parquet(f"{out}/sp_{row.sample_id}.parquet", index=False)

"""Per-cell counts on the 121 CosMx 1K ∩ Xenium 377 shared genes, appendix + ileum stores.
Same gene filter and keep rule as ../scripts/01_extract.py. usage: python 01_shared_counts.py stores.tsv genes.csv outdir"""
import sys, re, numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
CTRL = re.compile(r"^(Negative|NegPrb|SystemControl|NegControl|UnassignedCodeword|BLANK|Deprecated|Intergenic|falsecode)", re.I)
MIN_COUNTS = 5
lst = pd.read_csv(sys.argv[1], sep="\t"); shared = pd.read_csv(sys.argv[2]).gene.tolist(); out = sys.argv[3]
rows = []
for r in lst.itertuples():
    a = ad.read_zarr(r.zarr_path + "/tables/table")
    genes = [g for g in a.var_names if not CTRL.match(g)]
    if "feature_types" in a.var:
        genes = [g for g in genes if a.var.loc[g, "feature_types"] == "Gene Expression"]
    X = sp.csr_matrix(a.layers["raw"] if "raw" in a.layers else a.X)
    Xg = X[:, a.var_names.get_indexer(genes)]
    sh = [g for g in shared if g in set(genes)]
    Xs = X[:, a.var_names.get_indexer(sh)]
    tot = np.asarray(Xg.sum(1)).ravel()
    o = a.obs
    keep = o["qc_pass"].astype(bool).to_numpy() if (r.platform == "cosmx" and "qc_pass" in o) else np.ones(len(o), bool)
    keep &= tot >= MIN_COUNTS
    d = pd.DataFrame({"sample_id": r.sample_id, "platform": r.platform, "donor_core": o["donor_core"].astype(str).to_numpy(),
                      "total_counts": tot, "shared_counts": np.asarray(Xs.sum(1)).ravel(),
                      "shared_genes": np.asarray((Xs > 0).sum(1)).ravel(),
                      "area_um2": o["Area.um2" if r.platform == "cosmx" else "cell_area"].to_numpy(float), "keep": keep})
    rows.append(d[d.keep]); print(r.sample_id, len(sh), "shared genes present", int(keep.sum()), "kept", flush=True)
pd.concat(rows).to_parquet(f"{out}/shared_counts_cells.parquet")

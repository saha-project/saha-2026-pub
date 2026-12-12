"""Per-store extraction for the CosMx-vs-Xenium shared-core comparison (runs on Cayuga).

usage: python 01_extract.py <store_list.tsv> <task_index> <outdir>
store_list.tsv columns: sample_id, platform, panel, zarr_path   (one row per store)

Writes, per store:
  pb_<sample>.parquet     pseudobulk raw counts, rows = donor_core, cols = genes (+ n_cells)
  cells_<sample>.parquet  per-cell metrics (counts, genes, area, controls, cell_type_broad)
  ctrl_<sample>.json      store-level control-feature tallies (Xenium transcripts table)
Read-only on the release stores.
"""
import sys, json, re, os
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp

CTRL = re.compile(r"^(Negative|NegPrb|SystemControl|NegControl|UnassignedCodeword|BLANK|Deprecated|Intergenic|falsecode)", re.I)
MIN_COUNTS = 5  # ponytail: one uniform per-cell floor for both platforms; documented in REPORT

lst = pd.read_csv(sys.argv[1], sep="\t")
row = lst.iloc[int(sys.argv[2])]
out = sys.argv[3]
z = row.zarr_path
a = ad.read_zarr(z + "/tables/table")

genes = np.array([g for g in a.var_names if not CTRL.match(g)])
if "feature_types" in a.var:
    genes = np.array([g for g in genes if a.var.loc[g, "feature_types"] == "Gene Expression"])
X = a.layers["raw"] if "raw" in a.layers else a.X
X = sp.csr_matrix(X)
gi = a.var_names.get_indexer(genes)
Xg = X[:, gi]
assert np.allclose(Xg.data[:10000], np.round(Xg.data[:10000])), "matrix is not raw counts"

o = a.obs
tot = np.asarray(Xg.sum(1)).ravel()
ng = np.asarray((Xg > 0).sum(1)).ravel()
if row.platform == "cosmx":
    area = o["Area.um2"].to_numpy(float)
    neg = o["nCount_negprobes"].to_numpy(float) if "nCount_negprobes" in o else np.nan
    if "control_probes" in a.obsm:  # 1K: negatives live in obsm
        cp = a.obsm["control_probes"]
        neg = cp[[c for c in cp.columns if c.startswith("Negative")]].to_numpy().sum(1)
    elif any(v.startswith("Negative") for v in a.var_names):  # 6K: negatives are var columns
        neg = np.asarray(X[:, [i for i, v in enumerate(a.var_names) if v.startswith("Negative")]].sum(1)).ravel()
    n_neg_probes = (len([c for c in a.obsm["control_probes"].columns if c.startswith("Negative")])
                    if "control_probes" in a.obsm else sum(v.startswith("Negative") for v in a.var_names))
    fc = o["nCount_falsecode"].to_numpy(float) if "nCount_falsecode" in o else np.full(len(o), np.nan)
    keep = (o["qc_pass"].astype(bool).to_numpy() if "qc_pass" in o else np.ones(len(o), bool))
else:
    area = o["cell_area"].to_numpy(float)
    neg = o["control_probe_counts"].to_numpy(float) if "control_probe_counts" in o else np.full(len(o), np.nan)
    fc = np.full(len(o), np.nan)
    n_neg_probes = np.nan
    keep = np.ones(len(o), bool)
keep &= tot >= MIN_COUNTS

cells = pd.DataFrame({
    "sample_id": row.sample_id, "platform": row.platform, "panel": row.panel,
    "donor_core": o["donor_core"].astype(str).to_numpy(),
    "total_counts": tot, "n_genes": ng, "area_um2": area, "neg_counts": neg, "falsecode_counts": fc,
    "cell_type_broad": o["cell_type_broad"].astype(str).to_numpy() if "cell_type_broad" in o else "NA",
    "keep": keep,
})
cells.to_parquet(f"{out}/cells_{row.sample_id}.parquet")

# pseudobulk (kept cells only)
k = np.where(keep)[0]
dc = cells.donor_core.to_numpy()[k]
cores = np.unique(dc)
M = sp.csr_matrix((np.ones(len(k)), (pd.Categorical(dc, cores).codes, np.arange(len(k)))), shape=(len(cores), len(k)))
pb = pd.DataFrame((M @ Xg[k]).toarray(), index=cores, columns=genes)
pb.insert(0, "n_cells", np.bincount(pd.Categorical(dc, cores).codes))
pb.to_parquet(f"{out}/pb_{row.sample_id}.parquet")

# store-level control tallies
ctrl = {"sample_id": row.sample_id, "n_gene_features": int(len(genes)), "n_neg_probes_cosmx": n_neg_probes,
        "cosmx_falsecode_features": int(a.obsm["control_probes"].columns.str.startswith("SystemControl").sum())
        if "control_probes" in a.obsm else None}
if row.platform == "xenium" and os.path.isdir(z + "/points/transcripts"):  # IBD Xenium stores ship no points
    import pyarrow.parquet as pq, glob
    files = sorted(glob.glob(z + "/points/transcripts/points.parquet/*.parquet")) or sorted(glob.glob(z + "/points/transcripts/**/*.parquet", recursive=True))
    cols = pq.read_schema(files[0]).names
    ctrl["points_columns"] = cols
    fcol = "feature_name" if "feature_name" in cols else None
    if fcol:
        tally = {}
        for f in files:
            use = [fcol] + [c for c in ("cell_id", "qv") if c in cols]
            t = pq.read_table(f, columns=use).to_pandas()
            t[fcol] = t[fcol].astype(str)
            incell = (t["cell_id"].astype(str) != "UNASSIGNED") if "cell_id" in t else pd.Series(True, index=t.index)
            if "qv" in t:
                hq = t["qv"] >= 20
            else:
                hq = pd.Series(True, index=t.index)
            cls = t[fcol].str.extract(r"^(NegControlProbe|NegControlCodeword|UnassignedCodeword|DeprecatedCodeword|GenomicControl|Intergenic|BLANK)", expand=False).fillna("gene")
            g = pd.DataFrame({"cls": cls, "in_cell": incell, "hq": hq}).value_counts()
            for kk, v in g.items():
                tally["|".join(map(str, kk))] = tally.get("|".join(map(str, kk)), 0) + int(v)
        ctrl["tally"] = tally
        ctrl["n_features_by_class"] = None
        # distinct feature counts per class (to normalise per-probe rates)
        allnames = set()
        for f in files:
            allnames |= set(pd.unique(pq.read_table(f, columns=[fcol]).to_pandas()[fcol].astype(str)))
        s = pd.Series(sorted(allnames))
        ctrl["n_features_by_class"] = s.str.extract(r"^(NegControlProbe|NegControlCodeword|UnassignedCodeword|DeprecatedCodeword|GenomicControl|Intergenic|BLANK)", expand=False).fillna("gene").value_counts().to_dict()
json.dump(ctrl, open(f"{out}/ctrl_{row.sample_id}.json", "w"), default=str)
print("done", row.sample_id, a.shape, int(keep.sum()))

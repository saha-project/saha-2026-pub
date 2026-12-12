"""Cayuga extraction (read-only on sources). Writes compact tables to OUT.

Protein: per-organ SCIMAP objects (PRT_{ORG}_SM.h5ad; obs carries SCIMAP `phenotype`
and MaxFuse-transferred `celltype_mf`).  RNA: SAHA_All_RNA.h5ad (== local
SAHA_All_RNA_share.h5ad, identical byte size).
Outputs:
  prt_cells.parquet   per protein cell: organ, SAHA_name, cell_id, x, y, phenotype, celltype_mf
  rna_cells.parquet   per RNA cell: SAHA_name, organcode, fov, x, y, Insitutype_Broad
  prt_pseudobulk.csv  per (organ, SAHA_name, phenotype): n, mean log1p(normalized) per marker
  rna_pseudobulk.csv  per (SAHA_name, Insitutype_Broad): n, mean X (log-norm) and frac raw>0 per gene
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import h5py, numpy as np, pandas as pd, sys, os

SRC = f"{SAHA_DATA_DIR}/atlas_integration"
OUT = f"{SAHA_DATA_DIR}/analysis/H_maxfuse/out"
CONV = sys.argv[1]  # protein_gene_conversion.csv from saha-maxfuse
ORGANS = ["APE", "BM", "COL", "ILE", "LIV", "LN", "PANC", "PROS", "STO"]


def col(o, k):
    d = o[k]
    if isinstance(d, h5py.Group):
        cats = d["categories"][:].astype(str)
        codes = d["codes"][:]
        v = np.where(codes >= 0, cats[np.clip(codes, 0, None)], "nan")
        return v
    v = d[:]
    return v.astype(str) if v.dtype.kind in "OS" else v


def csr_group_means(X, groups, cols, chunk=200_000, binarize=False, transform=None):
    """Mean over rows per group for selected columns of an on-disk CSR matrix."""
    n = X.attrs["shape"][0]
    ng = groups.max() + 1
    colmap = -np.ones(X.attrs["shape"][1], dtype=np.int64)
    colmap[cols] = np.arange(len(cols))
    sums = np.zeros((ng, len(cols)))
    indptr = X["indptr"][:]
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        a, b = indptr[s], indptr[e]
        data = X["data"][a:b].astype(np.float64)
        idx = X["indices"][a:b]
        rows = np.repeat(np.arange(s, e), np.diff(indptr[s:e + 1]))
        keep = colmap[idx] >= 0
        v = data[keep]
        if binarize:
            v = (v > 0).astype(float)
        elif transform is not None:
            v = transform(v)
        np.add.at(sums, (groups[rows[keep]], colmap[idx[keep]]), v)
    cnt = np.bincount(groups, minlength=ng)[:, None]
    return sums / np.maximum(cnt, 1)


os.makedirs(OUT, exist_ok=True)
conv = pd.read_csv(CONV)

# ---------------- protein ----------------
cells, pb = [], []
for org in ORGANS:
    f = h5py.File(f"{SRC}/00_SciMap_OrganWisePRTCellTyped_h5ad/PRT_{org}_SM.h5ad", "r")
    o = f["obs"]
    df = pd.DataFrame({k: col(o, k) for k in ["SAHA_name", "cell_id", "SAHA_cellID", "CenterX_global_px",
                                                "CenterY_global_px", "phenotype", "celltype_mf"]})
    df.insert(0, "organ", org)
    cells.append(df)
    var = f["var"][f["var"].attrs["_index"]][:].astype(str)
    key = df["SAHA_name"] + "|" + df["phenotype"].str.replace("likely-", "", regex=False)
    codes, uniq = pd.factorize(key)
    m = csr_group_means(f["layers"]["normalized"], codes, np.arange(len(var)), transform=np.log1p)
    t = pd.DataFrame(m, columns=var)
    t.insert(0, "n", np.bincount(codes))
    t.insert(0, "phenotype", [u.split("|")[1] for u in uniq])
    t.insert(0, "SAHA_name", [u.split("|")[0] for u in uniq])
    t.insert(0, "organ", org)
    pb.append(t)
    print(org, len(df), flush=True)
pd.concat(cells).to_parquet(f"{OUT}/prt_cells.parquet")
pd.concat(pb).to_csv(f"{OUT}/prt_pseudobulk.csv", index=False)

# ---------------- RNA ----------------
f = h5py.File(f"{SRC}/SAHA_All_RNA.h5ad", "r")
o = f["obs"]
r = pd.DataFrame({k: col(o, k) for k in ["SAHA_name", "SAHA_organcode", "fov", "CenterX_global_px",
                                          "CenterY_global_px", "Insitutype_Broad"]})
r.to_parquet(f"{OUT}/rna_cells.parquet")
print("RNA cells", len(r), flush=True)
var = f["var"][f["var"].attrs["_index"]][:].astype(str)
genes = sorted({g for s in conv["RNA name"] if "Ignore" not in s for g in s.split("/") if g in set(var)})
gi = np.array([np.where(var == g)[0][0] for g in genes])
key = r["SAHA_name"] + "|" + r["Insitutype_Broad"]
codes, uniq = pd.factorize(key)
mean = csr_group_means(f["X"], codes, gi)
det = csr_group_means(f["layers"]["raw"], codes, gi, binarize=True)
out = []
for name, mat in [("mean", mean), ("det", det)]:
    t = pd.DataFrame(mat, columns=genes)
    t.insert(0, "stat", name)
    t.insert(0, "n", np.bincount(codes))
    t.insert(0, "Insitutype_Broad", [u.split("|")[1] for u in uniq])
    t.insert(0, "SAHA_name", [u.split("|")[0] for u in uniq])
    out.append(t)
pd.concat(out).to_csv(f"{OUT}/rna_pseudobulk.csv", index=False)
print("done", flush=True)

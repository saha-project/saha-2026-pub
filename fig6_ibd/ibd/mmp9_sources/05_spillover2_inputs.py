"""Inputs for the density-covariate tests (06_spillover2.py), row-aligned to B_ibd/cache.

Per cell: nCount (total transcripts over the full panel), raw counts of the 9 shared IFN-gamma score genes (summed),
and raw + log-normalised values for MMP9, the 10 MMP9 control genes (03_control_genes.py), the 3 shared crypt-niche
genes (BMP2, BMP4, RSPO3) and the crypt control pools.
nCount: sum of the full-panel raw matrix (cohort 1 SAHA_IBD_RNA 'raw', healthy SAHA_ILE_RNA 'raw', cohort 2 1K mtx);
cohort 2 CosMx 6K / Xenium 5K h5ads only hold 2,551 genes, so nCount_Nanostring / nCount_Xenium from the cohort 2
Seurat metadata (cache/dulai/*_meta.csv) are used.
Crypt control pools (rule fixed before testing): for each crypt gene, the 10 eligible genes (same 428 as
03_control_genes.py, minus the 10 MMP9 controls) with the smallest mean |log2(det / det_crypt gene)| over the five
datasets. 20 control sets = one gene drawn from each pool (numpy seed 0), no repeated set.
Outputs: spillover2_inputs.parquet, spillover2_crypt_control_sets.csv
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import os, glob
import numpy as np, pandas as pd, anndata as ad, scipy.io, scipy.sparse as sp

ROOT = f"{SAHA_DATA_DIR}/2025_SAHA"
EXP = f"{ROOT}/Analysis/IBD_Exploration/outputs"
B = f"{ROOT}/Analysis/Cell_Resource_2026/B_ibd"
HERE = os.path.dirname(os.path.abspath(__file__))
IFN9 = ["STAT1", "CXCL9", "CXCL10", "OAS1", "MX1", "TAP1", "TAP2", "IDO1", "IFNG"]  # = GENESETS['shared1k']['IFNG']
CRYPT = ["BMP2", "BMP4", "RSPO3"]

ch = pd.read_csv(f"{HERE}/control_gene_choice.csv", index_col=0)
CTRL = list(ch.index[1:11])
DSC = ["C2_CosMx6K", "C2_Xenium5K", "C1_CosMx6K", "SAHA_H_CosMx1K", "C2_CosMx1K"]
elig = ch.iloc[1:].drop(index=CTRL + CRYPT, errors="ignore")
pools, rng = {}, np.random.default_rng(0)
for g in CRYPT:
    d = np.log2(elig[DSC].astype(float) / ch.loc[g, DSC].astype(float)).abs().mean(1).sort_values()
    pools[g] = list(d.index[:10])
sets = set()
while len(sets) < 20:
    sets.add(tuple(rng.choice(pools[g]) for g in CRYPT))
sets = sorted(sets)
pd.DataFrame(sets, columns=[f"for_{g}" for g in CRYPT]).assign(set=[f"CSET{i + 1:02d}" for i in range(20)]).to_csv(
    f"{HERE}/spillover2_crypt_control_sets.csv", index=False)
print("crypt detection:", ch.loc[CRYPT, DSC].round(4).to_dict("index"))
print("pools:", pools)
GENES = sorted(set(["MMP9"] + CTRL + CRYPT + [g for s in sets for g in s]))
NEED = sorted(set(GENES + IFN9))


def lognorm(C):
    C = sp.csr_matrix(C, dtype=np.float32)
    tot = np.asarray(C.sum(1)).ravel(); tot[tot == 0] = 1
    C = sp.diags(1e4 / tot) @ C
    C.data = np.log1p(C.data)
    return C.tocsr()


def stack(X, n=50_000):
    return sp.vstack([sp.csr_matrix(X[i:i + n]) for i in range(0, X.shape[0], n)]).tocsr()


def frame(ds, R, L, var, ncount):
    var = pd.Index(var)
    ir, il = var.get_indexer(NEED), var.get_indexer(GENES)
    assert (ir >= 0).all() and (il >= 0).all(), (ds, [g for g, i in zip(NEED, ir) if i < 0])
    Rr = R[:, ir].toarray().astype(np.float32); Ll = L[:, il].toarray().astype(np.float32)
    df = pd.DataFrame({"nCount": np.asarray(ncount, np.float32),
                       "raw_IFN9": Rr[:, [NEED.index(g) for g in IFN9]].sum(1)})
    for g in GENES:
        df[f"raw_{g}"] = Rr[:, NEED.index(g)]
        df[f"ln_{g}"] = Ll[:, GENES.index(g)]
    c = pd.read_parquet(f"{B}/cache/{ds}.parquet", columns=["cell", "MMP9"])
    assert len(c) == len(df) and np.allclose(c.MMP9, df.ln_MMP9, atol=1e-4), ds  # alignment / normalisation check
    df.insert(0, "dataset", ds); df.insert(0, "cell", c.cell.values)
    return df


out = []
for ds, f, rds, col, pref in [("C2_CosMx6K", "cosmx_c1_spatial", "CosMx_6k_4", "nCount_Nanostring", "cosmx_c1_"),
                              ("C2_Xenium5K", "xenium_c1_spatial", "Xenium_5K_4", "nCount_Xenium", "xenium_c1_")]:
    a = ad.read_h5ad(f"{EXP}/{f}.h5ad", backed="r")
    nc = {}
    for m in glob.glob(f"{B}/cache/dulai/{rds}/*_meta.csv"):
        sid = os.path.basename(m).split("_")[0]
        t = pd.read_csv(m, usecols=["cell", col])
        nc.update(dict(zip(pref + sid + "_" + t.cell.astype(str), t[col])))
    n = pd.Series(a.obs_names).map(nc)
    assert n.notna().all(), (ds, n.isna().sum())
    out.append(frame(ds, stack(a.layers["counts"]), stack(a.X), list(a.var_names), n.values)); a.file.close()
for ds, f in [("C1_CosMx6K", f"{ROOT}/Analysis/IBD_integration/SAHA_IBD_RNA.h5ad"),
              ("SAHA_H_CosMx1K", f"{ROOT}/Data/preprocessed/h5ad/RNA/SAHA_ILE_RNA.h5ad")]:
    a = ad.read_h5ad(f, backed="r")
    R = stack(a.layers["raw"])
    # cohort 1 lognorm in the cache is over the 2,551 shared genes (IBD_Exploration .X): use that file for ln_*
    if ds == "C1_CosMx6K":
        b = ad.read_h5ad(f"{EXP}/cosmx_c2_spatial.h5ad", backed="r")
        Lb, vb = stack(b.X), list(b.var_names); b.file.close()
        df = frame(ds, R[:, pd.Index(a.var_names).get_indexer(vb)], Lb, vb, np.asarray(R.sum(1)).ravel())
    else:
        df = frame(ds, R, lognorm(R), list(a.var_names), np.asarray(R.sum(1)).ravel())
    out.append(df); a.file.close()
nc = pd.read_csv(f"{ROOT}/Analysis/IBD_integration/Dulai_IBD_data/NC_compare_11122025_meta.csv", encoding="utf-8-sig")
sids = sorted(nc[nc.panel == "CosMx 1K"].sample_id)
gl = {s: open(f"{B}/cache/dulai/CosMx_1k_16/{s}_genes.txt").read().splitlines() for s in sids}
g0 = sorted(set.intersection(*map(set, gl.values())))
Rs, Ls, Ns = [], [], []
for s in sids:
    C = scipy.io.mmread(f"{B}/cache/dulai/CosMx_1k_16/{s}_counts.mtx").T.tocsr()
    assert C.shape[1] == len(gl[s])
    idx = pd.Index(gl[s]).get_indexer(g0)
    Rs.append(C[:, idx]); Ls.append(lognorm(C)[:, idx]); Ns.append(np.asarray(C.sum(1)).ravel())
out.append(frame("C2_CosMx1K", sp.vstack(Rs).tocsr(), sp.vstack(Ls).tocsr(), g0, np.concatenate(Ns)))
res = pd.concat(out, ignore_index=True)
res.to_parquet(f"{HERE}/spillover2_inputs.parquet", index=False)
print(res.groupby("dataset")[["nCount", "raw_IFN9"]].median())

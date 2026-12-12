"""T1b, Fig 5F as published (PC_marker): the marker rule (IGH+IGKC+JCHAIN raw >= 10 and >= 30% of nCount) depends on
depth, so every gut cell is thinned (binomial, each cell to the pooled LN median nCount over all QC-passing LN cells;
cells already below it untouched), the rule is re-applied to the thinned counts, and IgA1-/IgG1-dominant fractions
are recomputed. Donors as units; exact two-sided MWU LN vs each gut organ; 5 thinning replicates averaged.
Output: t1b_pc_marker_thinned.csv
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import os
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from scipy import stats

ROOT = f"{SAHA_DATA_DIR}/2025_SAHA"
HERE = os.path.dirname(os.path.abspath(__file__))
ISO = ["IGHA1", "IGHG1", "IGHG2", "IGHM", "IGHD"]
G = ISO + ["IGKC", "JCHAIN"]
rng = np.random.default_rng(1)
D = {}
for org in ["LN", "APE", "ILE", "COL"]:
    a = ad.read_h5ad(f"{ROOT}/Data/preprocessed/h5ad/RNA/SAHA_{org}_RNA.h5ad", backed="r")
    ob = a.obs
    keep = ~ob.qcCellsFlagged.astype(str).str.lower().isin(["true", "1"]).to_numpy() if org == "LN" else np.ones(len(ob), bool)
    idx = pd.Index(a.var_names).get_indexer(G)
    R = sp.vstack([sp.csr_matrix(a.layers["raw"][i:i + 50000])[:, idx] for i in range(0, a.n_obs, 50000)]).toarray()
    D[org] = dict(R=R[keep], lib=ob.nCount_RNA.to_numpy(float)[keep],
                  unit=(ob.SAHA_Sample.astype(str) + "__" + ob.SAHA_batchcode.astype(str)).to_numpy()[keep],
                  sample=ob.SAHA_Sample.astype(str).to_numpy()[keep])
    a.file.close()
target = np.median(D["LN"]["lib"])


def metrics(R, lib, unit, sample, org, version):
    ig = R.sum(1)
    pcm = (ig >= 10) & (ig / np.maximum(lib, 1) >= 0.3)
    out = []
    for u in np.unique(unit):
        if (unit == u).sum() < 2000:
            continue
        m = (unit == u) & pcm
        X = R[m][:, :5]
        pos = X.sum(1) > 0
        d = np.argmax(X[pos], 1) if pos.any() else np.array([])
        out.append(dict(organ=org, version=version, unit=u, sample=sample[unit == u][0], n_pc=int(m.sum()),
                        dom_IGHA1=float((d == 0).mean()) if pos.any() else np.nan,
                        dom_IGHG1=float((d == 1).mean()) if pos.any() else np.nan))
    return out


rows = []
for org, d in D.items():
    rows += metrics(d["R"], d["lib"], d["unit"], d["sample"], org, "obs")
    if org == "LN":
        rows += [dict(r, version="thin") for r in metrics(d["R"], d["lib"], d["unit"], d["sample"], org, "obs")]
        continue
    p = np.minimum(1, target / np.maximum(d["lib"], 1))
    reps = []
    for k in range(5):
        Rt = rng.binomial(d["R"].astype(int), p[:, None])
        reps.append(pd.DataFrame(metrics(Rt, d["lib"] * p, d["unit"], d["sample"], org, "thin")))
    rows += pd.concat(reps).groupby(["organ", "version", "unit", "sample"], as_index=False).mean(numeric_only=True).to_dict("records")
u = pd.DataFrame(rows)
don = u.groupby(["organ", "version", "sample"], as_index=False).mean(numeric_only=True)
tests = []
for v in ("obs", "thin"):
    for metric in ("dom_IGHA1", "dom_IGHG1"):
        for g in ("APE", "ILE", "COL"):
            a_, b_ = don[(don.organ == "LN") & (don.version == v)][metric], don[(don.organ == g) & (don.version == v)][metric]
            tests.append(dict(version=v, metric=metric, comparison=f"LN vs {g}", LN_mean=a_.mean(), gut_mean=b_.mean(),
                              n=f"{len(a_)} vs {len(b_)}", p=stats.mannwhitneyu(a_, b_, alternative="two-sided", method="exact").pvalue))
t = pd.DataFrame(tests)
t.to_csv(f"{HERE}/t1b_pc_marker_thinned.csv", index=False)
u.to_csv(f"{HERE}/t1b_pc_marker_per_unit.csv", index=False)
print(f"target depth (LN median nCount, all QC cells) = {target:.0f}; gut medians:",
      {o: float(np.median(D[o]['lib'])) for o in ('APE', 'ILE', 'COL')})
print(u.groupby(["organ", "version"]).n_pc.sum())
print(t.round(4).to_string(index=False))

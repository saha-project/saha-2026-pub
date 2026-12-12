"""Panel-restricted reference profiles (10x cells, decontX ambient-corrected counts) from Tabula Sapiens (CELLxGENE) organ h5ads.

Per organ: mean per-cell proportion profile over the CosMx panel genes for every TS cell_type with >= MINC cells,
plus CL id and donor count. Output refs/profiles_<organ>.csv (rows = cell types) and refs/ref_celltypes.csv.
Run on Cayuga (cosmx-spatial env). Read-only on sources.
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import glob, sys, numpy as np, pandas as pd, anndata as ad, zarr, scipy.sparse as sp
from anndata.io import read_elem

P = f"{SAHA_DATA_DIR}/analysis/M_reannot"
R = f"{SAHA_DATA_DIR}/release_v1"
MINC = 20
# organ -> TS files used (Large_Intestine adds IgA plasma cells for the cross-organ plasma/B classifier)
REFS = {"lymph_node": ["Lymph_Node"], "pancreas": ["Pancreas"], "liver": ["Liver"], "bone_marrow": ["Bone_Marrow"],
        "gut_plasma": ["Large_Intestine"]}

panel = set()
for z in glob.glob(R + "/saha-v1-*/SAHA_CR_*.zarr"):
    panel |= set(read_elem(zarr.open(z + "/tables/table/var", mode="r")).index)
panel = sorted(panel)
print("panel genes (union over CosMx RNA acquisitions):", len(panel), flush=True)

rows = []
for organ, files in REFS.items():
    profs = []
    for f in files:
        a = ad.read_h5ad(f"{P}/refs/TS_{f}.h5ad")
        a = a[a.obs.assay.astype(str).str.startswith("10x")]          # droplet cells only (Smart-seq2 has other gene biases)
        X = a.layers["decontXcounts"]                                    # ambient-RNA-corrected counts (TS decontX)
        sym = a.var["feature_name"].astype(str).values
        keep = np.isin(sym, panel)
        X = sp.csr_matrix(X)[:, np.where(keep)[0]]
        g = sym[keep]
        tot = np.asarray(X.sum(1)).ravel()
        ok = tot >= 20
        Xn = sp.diags(1 / np.maximum(tot, 1)) @ X
        obs = a.obs
        print(f, a.n_obs, "panel genes matched", keep.sum(), flush=True)
        for (ct, cl), idx in obs[ok].groupby(["cell_type", "cell_type_ontology_term_id"], observed=True).indices.items():
            ii = np.where(ok)[0][idx]
            if len(ii) < MINC:
                continue
            m = np.asarray(Xn[ii].mean(0)).ravel()
            profs.append(pd.Series(m, index=g, name=ct).groupby(level=0).sum())
            rows.append(dict(ref=organ, source=f"Tabula Sapiens {f}", cell_type=ct, CL=cl, n_cells=len(ii),
                             n_donors=obs.iloc[ii].donor_id.nunique(), median_panel_counts=float(np.median(tot[ii]))))
    pr = pd.DataFrame(profs)
    pr.reindex(columns=panel, fill_value=0).to_csv(f"{P}/refs/profiles_{organ}.csv")
pd.DataFrame(rows).to_csv(f"{P}/refs/ref_celltypes.csv", index=False)
print(pd.DataFrame(rows).to_string())

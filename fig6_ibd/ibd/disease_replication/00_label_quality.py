"""Label reliability per dataset x lineage: detection rate (raw count > 0) of a lineage marker in cells carrying the
label vs all other labelled cells (ratio; 'specificity'). Flag rule (fixed before the contrasts): ratio < 2 = weak.
Markers: Epithelial EPCAM; Myeloid CD68; T/NK CD3E; B MS4A1; Plasma MZB1; Mesenchymal PDGFRB; Endothelial PECAM1;
coarse Lymphoid (B + T/NK) CD3E or MS4A1; coarse Stromal (Mes + Endo + Neuron) PDGFRB or PECAM1.
Output: label_quality.csv
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import os, glob
import numpy as np, pandas as pd, anndata as ad, scipy.io, scipy.sparse as sp

ROOT = f"{SAHA_DATA_DIR}/2025_SAHA"
B = f"{ROOT}/Analysis/Cell_Resource_2026/B_ibd"
X377 = f"{ROOT}/Analysis/Cell_Resource_2026/D_platform/spatial_replicability/cache/Xenium_MT_16"
HERE = os.path.dirname(os.path.abspath(__file__))
G = ["EPCAM", "CD68", "CD3E", "MS4A1", "MZB1", "PDGFRB", "PECAM1"]
FINE = {"Epithelial": ["EPCAM"], "Myeloid": ["CD68"], "T/NK": ["CD3E"], "B": ["MS4A1"], "Plasma": ["MZB1"],
        "Mesenchymal": ["PDGFRB"], "Endothelial": ["PECAM1"]}
COARSE_OF = {"B": "Lymphoid", "T/NK": "Lymphoid", "Mesenchymal": "Stromal", "Endothelial": "Stromal", "Neuron": "Stromal",
             "Epithelial": "Epithelial", "Myeloid": "Myeloid", "Plasma": "Plasma"}
COARSE = {"Epithelial": ["EPCAM"], "Myeloid": ["CD68"], "Lymphoid": ["CD3E", "MS4A1"], "Plasma": ["MZB1"],
          "Stromal": ["PDGFRB", "PECAM1"]}


def stack(X, n=50_000):
    return sp.vstack([sp.csr_matrix(X[i:i + n]) for i in range(0, X.shape[0], n)]).tocsr()


def pos(R, var):
    var = pd.Index(var)
    return {g: (np.asarray(R[:, var.get_loc(g)].todense()).ravel() > 0) if g in var else None for g in G}


def rows(ds, lab, P):
    out = []
    lab = pd.Series(lab).astype(str).to_numpy()
    ok = np.isin(lab, list(COARSE_OF))
    for level, table, labs in (("fine", FINE, lab), ("coarse", COARSE, np.array([COARSE_OF.get(x, "NA") for x in lab]))):
        for L, genes in table.items():
            if any(P[g] is None for g in genes) or not (labs == L).any():
                out.append(dict(dataset=ds, level=level, lineage=L, marker="+".join(genes), n=int((labs == L).sum()),
                                in_type=np.nan, other=np.nan, ratio=np.nan)); continue
            p = np.logical_or.reduce([P[g] for g in genes])
            a, b = p[ok & (labs == L)].mean(), p[ok & (labs != L)].mean()
            out.append(dict(dataset=ds, level=level, lineage=L, marker="+".join(genes), n=int((labs == L).sum()),
                            in_type=a, other=b, ratio=a / b if b > 0 else np.inf))
    return out


res = []
E = f"{ROOT}/Analysis/IBD_Exploration/outputs"
for ds, f in (("C2_CosMx6K", "cosmx_c1_spatial"), ("C2_Xenium5K", "xenium_c1_spatial")):
    a = ad.read_h5ad(f"{E}/{f}.h5ad", backed="r")
    res += rows(ds, a.obs.ct_major, pos(stack(a.layers["counts"]), a.var_names)); a.file.close()
a = ad.read_h5ad(f"{ROOT}/Analysis/IBD_integration/SAHA_IBD_RNA.h5ad", backed="r")
lab = pd.read_parquet(f"{B}/cache/C1_CosMx6K.parquet", columns=["ct_major"]).ct_major
res += rows("C1_CosMx6K", lab, pos(stack(a.layers["raw"]), a.var_names)); a.file.close()
a = ad.read_h5ad(f"{ROOT}/Data/preprocessed/h5ad/RNA/SAHA_ILE_RNA.h5ad", backed="r")
lab = pd.read_parquet(f"{B}/cache/SAHA_H_CosMx1K.parquet", columns=["ct_major"]).ct_major
res += rows("SAHA_H_CosMx1K", lab, pos(stack(a.layers["raw"]), a.var_names)); a.file.close()
for ds, d in (("C2_CosMx1K", f"{B}/cache/dulai/CosMx_1k_16"), ("C2_Xenium377", X377)):
    labs, Ps = [], []
    for f in sorted(glob.glob(f"{d}/*_meta.csv")):
        sid = os.path.basename(f).split("_")[0]
        C = scipy.io.mmread(f"{d}/{sid}_counts.mtx").T.tocsr()
        genes = open(f"{d}/{sid}_genes.txt").read().splitlines(); cells = open(f"{d}/{sid}_cells.txt").read().splitlines()
        assert C.shape == (len(cells), len(genes))
        labs.append(pd.read_csv(f).set_index("cell").loc[cells].ct_major.astype(str).to_numpy()); Ps.append(pos(C, genes))
    P = {g: (None if Ps[0][g] is None else np.concatenate([p[g] for p in Ps])) for g in G}
    res += rows(ds, np.concatenate(labs), P)
q = pd.DataFrame(res)
q["weak"] = q.ratio < 2
q.to_csv(f"{HERE}/label_quality.csv", index=False)
pd.set_option("display.width", 200)
print(q.pivot_table(index=["level", "lineage"], columns="dataset", values="ratio").round(2).to_string())

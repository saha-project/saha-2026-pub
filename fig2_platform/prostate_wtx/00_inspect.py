SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import anndata as ad, zarr, numpy as np, pandas as pd, glob
EX=f"{SAHA_DATA_DIR}/release_v2/export"
for s in ["A2","A3"]:
    for t in ["rna","protein"]:
        a=ad.read_zarr(f"{EX}/SAHA_CosMx_PROS_{s}.zarr/tables/{t}")
        print(s,t,a.shape, a.X.dtype, type(a.X))
        print(" var head", list(a.var_names[:10]), a.var.columns.tolist())
        if t=="protein": print(" ALL prot vars", list(a.var_names))
        print(" Core_ID", a.obs["Core_ID"].nunique(), a.obs["Core_ID"].isna().mean(), "fov", a.obs.fov.nunique())
        print(" Run_Tissue_name", a.obs.Run_Tissue_name.value_counts().to_dict())
        print(" SAHA_Block_ID", a.obs.SAHA_Block_ID.value_counts(dropna=False).head(8).to_dict())
        print(" global", a.obsm["global"][:3], a.uns.get("pixel_size_um"))
        if t=="rna":
            print(" nCount_RNA", a.obs.nCount_RNA.describe().to_dict())
            print(" qcCellsPassed", a.obs.qcCellsPassed.value_counts().to_dict())
            c=[c for c in a.obs.columns if "InSituType" in c and "clusters" in c][0]
            print(" IST", a.obs[c].value_counts().to_dict())
            x=a.X[:1000]; print(" X sample max", x.max(), "sum row0", x[0].sum(), a.obs.nCount_RNA.iloc[0])
        else:
            c=[c for c in a.obs.columns if "final_cell_type" in c][0]
            print(" CELESTA", a.obs[c].value_counts().to_dict())
            print(" X sample", np.asarray(a.X[:3].todense() if hasattr(a.X,'todense') else a.X[:3])[:, :5])
            print(" layers", list(a.layers.keys()))
    if s=="A2":
        print("Core_ID x Composite", a.obs[["Core_ID","Composite_Core_ID"]].drop_duplicates().head(40).to_string())
r=glob.glob(f"{SAHA_DATA_DIR}/release_v1/saha-v1-*/SAHA_CR_*.zarr")
print(r)
a=ad.read_zarr(r[0]+"/tables/"+ [x for x in __import__('os').listdir(r[0]+"/tables") if not x.startswith('.')][0])
print("1K", r[0], a.shape, list(a.var_names[:20]))
XR=f"{SAHA_DATA_DIR}/release_v2/zarr/SAHA_XR_PROS_A2.zarr"
import os; print(os.listdir(XR+"/tables"))
x=ad.read_zarr(XR+"/tables/table"); print("XR", x.shape, x.obs.columns.tolist(), x.obsm.keys(), x.obs.head(2).to_string())
print(x.obsm["spatial"][:3] if "spatial" in x.obsm else None)

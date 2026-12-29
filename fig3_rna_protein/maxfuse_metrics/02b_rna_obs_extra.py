SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import h5py, numpy as np, pandas as pd
f=h5py.File(f"{SAHA_DATA_DIR}/atlas_integration/SAHA_All_RNA.h5ad","r"); o=f["obs"]
def col(k):
    d=o[k]
    if isinstance(d,h5py.Group):
        c=d["categories"][:].astype(str); x=d["codes"][:]; return np.where(x>=0,c[np.clip(x,0,None)],"nan")
    v=d[:]; return v.astype(str) if v.dtype.kind in "OS" else v
ks=["SAHA_organcode","SAHA_name","Insitutype_Broad","Insitutype_HCA_Broad","celltypist_pred_low_res","spatialclust_CellType","nCount_RNA","nFeature_RNA","Panel","QC_flagged","RNA_nbclust__posterior_probability"]
df=pd.DataFrame({k:col(k) for k in ks})
df.to_parquet(f"{SAHA_DATA_DIR}/analysis/H_maxfuse/out/rna_obs_extra.parquet")
pd.set_option("display.width",250)
print(df.groupby("SAHA_organcode")[["nCount_RNA","nFeature_RNA"]].median())
print(df.groupby("SAHA_organcode").Panel.value_counts())
for k in ["Insitutype_HCA_Broad","celltypist_pred_low_res","spatialclust_CellType"]:
    print(k); print(df[df.SAHA_organcode=="LN"][k].value_counts(normalize=True).head(15).round(3))
print(df[df.SAHA_organcode=="LN"].groupby("Insitutype_Broad")[["nCount_RNA","RNA_nbclust__posterior_probability"]].median())

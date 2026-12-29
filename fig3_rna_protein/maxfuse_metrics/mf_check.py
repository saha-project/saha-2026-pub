"""Label-free check of MaxFuse matching: protein marker means grouped by the transferred RNA label (celltype_mf)."""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import h5py, numpy as np, pandas as pd
SRC=f"{SAHA_DATA_DIR}/atlas_integration/00_SciMap_OrganWisePRTCellTyped_h5ad"
OUT=f"{SAHA_DATA_DIR}/analysis/H_maxfuse/out"
def col(o,k):
    d=o[k]
    if isinstance(d,h5py.Group):
        c=d["categories"][:].astype(str); x=d["codes"][:]; return np.where(x>=0,c[np.clip(x,0,None)],"nan")
    v=d[:]; return v.astype(str) if v.dtype.kind in "OS" else v
res=[]
for org in ["APE","BM","COL","ILE","LIV","LN","PANC","PROS","STO"]:
    f=h5py.File(f"{SRC}/PRT_{org}_SM.h5ad","r")
    var=f["var"][f["var"].attrs["_index"]][:].astype(str)
    X=f["layers"]["normalized"]
    if isinstance(X,h5py.Group):
        import scipy.sparse as sp
        X=sp.csr_matrix((X["data"][:],X["indices"][:],X["indptr"][:]),shape=X.attrs["shape"]).toarray()
    else: X=X[:]
    X=np.log1p(X)
    g=col(f["obs"],"celltype_mf")
    t=pd.DataFrame(X,columns=var); t["celltype_mf"]=g
    m=t.groupby("celltype_mf").mean(); m.insert(0,"n",t.groupby("celltype_mf").size()); m.insert(0,"organ",org)
    res.append(m.reset_index()); print(org,flush=True)
pd.concat(res).to_csv(f"{OUT}/prt_pseudobulk_by_celltype_mf.csv",index=False)

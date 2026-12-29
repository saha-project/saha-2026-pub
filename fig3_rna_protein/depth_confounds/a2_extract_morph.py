"""A2 input: per protein cell morphology-stain means (PanCK, CK8/18, CD45, CD3, CD68, Membrane) from SAHA_All_PRT.h5ad obs.
Read-only; obs columns only."""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import h5py, numpy as np, pandas as pd, sys
SRC = f"{SAHA_DATA_DIR}/atlas_integration/SAHA_All_PRT.h5ad"
def col(o, k):
    d = o[k]
    if isinstance(d, h5py.Group):
        c = d["categories"][:].astype(str); x = d["codes"][:]
        return np.where(x >= 0, c[np.clip(x, 0, None)], "nan")
    v = d[:]; return v.astype(str) if v.dtype.kind in "OS" else v
o = h5py.File(SRC, "r")["obs"]
keys = ["SAHA_cellID", "SAHA_name", "cell_id", "Area", "Mean.PanCK", "Mean.CK8.18", "Mean.CD45", "Mean.CD3", "Mean.CD68", "Mean.Membrane"]
pd.DataFrame({k: col(o, k) for k in keys}).to_parquet(sys.argv[1] + "/prt_morph.parquet")
print("done")

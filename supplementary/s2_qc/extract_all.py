SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
# S4 QC violins, round 9: every healthy-reference CosMx RNA (SAHA_CR) sample in the release, all organs.
# Read-only on the release zarrs. Writes per-cell QC obs (qc_pass kept where present) + a per-sample column report.
import glob, os, zarr, numpy as np, pandas as pd
from anndata.io import read_elem
R = f"{SAHA_DATA_DIR}/release_v1"
OUT = f"{SAHA_DATA_DIR}/analysis/s4_qc_violins_all"
C = ["nCount_RNA", "nFeature_RNA", "nCount_negprobes", "Area.um2", "AspectRatio", "Mean.PanCK", "Mean.CD68",
     "Mean.Membrane", "Mean.CD45", "Mean.DAPI", "qc_pass", "donor_core", "Panel", "fov"]
HEALTHY = {"APE", "COL", "ILE", "STO", "LIV", "LN", "PANC", "PROS", "BM"}
out, rep = [], []
for z in sorted(glob.glob(f"{R}/saha-v1-*/SAHA_CR_*.zarr")):
    s = os.path.basename(z)[len("SAHA_CR_"):-5]
    org = s.split("_")[0]
    if org not in HEALTHY:
        continue
    g = zarr.open(f"{z}/tables/table/obs", mode="r")
    d = pd.DataFrame({c: read_elem(g[c]) for c in C if c in g})
    d["sample_id"] = "SAHA_CR_" + s; d["organ"] = org; d["run"] = s.split("_")[-1]
    miss = [c for c in C if c not in g]
    rep.append(dict(sample_id=d.sample_id[0], organ=org, n_cells=len(d), missing=";".join(miss),
                    n_qc_pass=int(d.qc_pass.astype(bool).sum()) if "qc_pass" in d else -1,
                    panel=str(d.Panel.iloc[0]) if "Panel" in d else ""))
    print(rep[-1], flush=True)
    out.append(d)
d = pd.concat(out, ignore_index=True)
for c in ["donor_core", "Panel", "sample_id", "organ", "run"]:
    if c in d:
        d[c] = d[c].astype(str)
if "qc_pass" in d:
    d["qc_pass"] = d.qc_pass.astype("boolean")
d.to_parquet(f"{OUT}/s4_qc_obs_all.parquet")
pd.DataFrame(rep).to_csv(f"{OUT}/samples.csv", index=False)

"""Shared-core sample list -> store_list.tsv (sample_id, platform, panel, zarr_path)."""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import pandas as pd, sys, os
M = f"{SAHA_DATA_DIR}/saha-data-access/zenodo/measurements.csv"
m = pd.read_csv(M); m = m[m.assay_type == "rna"]
sh = m.groupby("donor_core").platform.nunique(); sh = sh[sh > 1].index
s = m[m.donor_core.isin(sh)][["sample_id", "platform", "panel_name"]].drop_duplicates()
stores = [l.strip() for l in open(sys.argv[1])]
base = {os.path.basename(p).removesuffix(".zarr").removesuffix("_RNA"): p for p in stores}
s["zarr_path"] = s.sample_id.map(base)
assert s.zarr_path.notna().all(), s[s.zarr_path.isna()]
s.rename(columns={"panel_name": "panel"}).to_csv(sys.argv[2], sep="\t", index=False)
m[m.donor_core.isin(sh)].to_csv(sys.argv[3], index=False)
print(len(s), s.platform.value_counts().to_dict(), len(sh))

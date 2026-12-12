"""Former Figure S10B as table columns: acquisitions and cells per organ x state x assay (open-tier release table only).
Output: release_contents_by_organ_state_assay.csv, for the summary sheet of Table S1."""
from pathlib import Path
import pandas as pd

REL = Path(__import__("os").environ.get("SAHA_DATA_DIR", "data")) / "saha-data-access/zenodo/release_breakdown.csv"
r = pd.read_csv(REL)
r["assay"] = r.platform.map({"cosmx": "CosMx", "xenium": "Xenium"}) + " " + r.assay_type.map({"rna": "RNA", "protein": "protein"})
r["state"] = r.condition.map({"normal": "healthy", "cancer": "cancer", "disease": "IBD"})
g = r.pivot_table(index=["organ", "state"], columns="assay", values="n_cells", aggfunc=["size", "sum"], fill_value=0)
g.columns = [f"{a} {'acquisitions' if k == 'size' else 'cells'}" for k, a in g.columns]
g["acquisitions"] = g.filter(like="acquisitions").sum(axis=1)
g["cells"] = g.filter(like=" cells").sum(axis=1)
assert g.acquisitions.sum() == 126 and g.cells.sum() == r.n_cells.sum()
g.reset_index().to_csv(Path(__file__).with_name("release_contents_by_organ_state_assay.csv"), index=False)
print(g.to_string()); print("total", g.acquisitions.sum(), g.cells.sum())

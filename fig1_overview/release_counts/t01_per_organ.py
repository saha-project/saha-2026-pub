"""Task 1: per-organ cells/acquisitions at object level (samples.parquet n_cells) and measurement level
(measurements.csv = cells assigned to a donor core), and the per-object difference."""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import pandas as pd, os
R = f"{SAHA_DATA_DIR}/saha-data-access/"
OUT = os.path.dirname(os.path.abspath(__file__))
s = pd.read_parquet(R + "data/samples.parquet"); m = pd.read_csv(R + "zenodo/measurements.csv")
s["mod"] = s.platform + " " + s.assay_type + " | " + s.panel_name
t = s.groupby("organ").agg(acquisitions=("sample_id", "size"), cells_object=("n_cells", "sum"))
t = t.join(m.groupby("organ").agg(cells_in_cores=("cells", "sum"), measurements=("cells", "size"), donor_cores=("donor_core", "nunique")))
t["unassigned"] = t.cells_object - t.cells_in_cores
t = t.join(s.pivot_table(index="organ", columns="mod", values="sample_id", aggfunc="size", fill_value=0))
t.loc["total"] = t.sum(numeric_only=True); t.loc["total", "donor_cores"] = m.donor_core.nunique()
t.to_csv(f"{OUT}/t01_per_organ.csv"); print(t.T.to_string())
d = (s.set_index("sample_id").n_cells - m.groupby("sample_id").cells.sum()); d = d[d != 0]
print("\nobjects with cells outside any donor core:\n", d.to_string(), "\nsum:", d.sum())
assert s.n_cells.sum() == 12408790 and m.cells.sum() == 12400047 and d.sum() == 8743

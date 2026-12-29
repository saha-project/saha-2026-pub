"""S4D round 9: per-organ subsample (30,000 qc_pass cells per organ) + full-count summary from s4_qc_obs_all.parquet.
Only samples with the release per-cell QC flag (qc_pass) are used; the pre-commercial 1,000-plex (TAP) runs have none."""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
from pathlib import Path
import numpy as np, pandas as pd
D = Path(SAHA_DATA_DIR, "analysis/A_verify/s4_qc_violins_all")
FIG = Path(f"{SAHA_DATA_DIR}/manuscript/figures/panels")
d = pd.read_parquet(D / "s4_qc_obs_all.parquet")
d = d[d.qc_pass.fillna(False).astype(bool)]  # TAP runs: qc_pass is NA -> excluded
assert set(d.run.str[:3]) <= {"EC0", "SJ0"}, d.run.unique()
met = ["nCount_RNA", "nFeature_RNA", "nCount_negprobes", "Area.um2", "AspectRatio", "Mean.PanCK", "Mean.CD68",
       "Mean.Membrane", "Mean.CD45", "Mean.DAPI"]
summ = d.groupby("organ").agg(n_cells=("organ", "size"), runs=("run", "nunique"), cores=("donor_core", "nunique"),
                              samples=("sample_id", lambda s: ";".join(sorted(s.unique()))))
summ = summ.join(d.groupby("organ")[met].median()).join(d.groupby("organ").nCount_negprobes.mean().rename("negprobe_mean"))
summ.to_csv(D / "s4_qc_summary_all.csv"); summ.to_csv(FIG / "v3_S4_qc_summary_all.csv")
sub = d.groupby("organ", group_keys=False).apply(lambda g: g.sample(min(len(g), 30000), random_state=0))
sub[["organ", "sample_id", "run", *met]].to_parquet(FIG / "v3_S4_qc_obs_all_sub30k.parquet")
print(summ.drop(columns="samples").round(3).to_string())

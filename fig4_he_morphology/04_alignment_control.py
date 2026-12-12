"""Alignment control: shift the mapped tiles by d um (8 directions) and recompute, per slide, the mean over the
12 lineages of the best |Spearman| with any morphotype across FOVs. Correct registration -> peak at d = 0.
Usage: 04_alignment_control.py MAPPED_DIR OUT_DIR"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.argv, (MAP, OUT) = sys.argv[:1] + [sys.argv[1], sys.argv[2]], (Path(sys.argv[1]), Path(sys.argv[2]))
sys.path.insert(0, str(Path(__file__).parent))
import importlib.util
spec = importlib.util.spec_from_file_location("fa", Path(__file__).parent / "03_fov_analysis.py")
fa = importlib.util.module_from_spec(spec); spec.loader.exec_module(fa)
orig = pd.read_parquet
rows = []
for slide in fa.SENS + ["SAHA_HE_COL_A1_EC02"]:
    for d in [0, 100, 250, 500, 1000]:
        vals = []
        for ang in (range(0, 360, 45) if d else [0]):
            dx, dy = d * np.cos(np.radians(ang)), d * np.sin(np.radians(ang))
            def rp(p, dx=dx, dy=dy):
                t = orig(p)
                if str(p).endswith(".tiles.parquet"): t["x_um"] += dx; t["y_um"] += dy
                return t
            fa.pd.read_parquet = rp
            X, Y, *_ = fa.fov_tables(slide)
            fa.pd.read_parquet = orig
            r = X.apply(lambda c: Y.apply(lambda l: c.corr(l, method="spearman"))).abs()
            vals.append(r.max(1).mean())
        rows.append(dict(slide=slide, shift_um=d, mean_best_abs_rho=np.mean(vals), n_dirs=len(vals)))
df = pd.DataFrame(rows); df.to_csv(OUT / "alignment_control_shift.csv", index=False)
print(df.pivot(index="slide", columns="shift_um", values="mean_best_abs_rho").round(3).to_string())

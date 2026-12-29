#!/usr/bin/env python
"""Export one zoom window (polygons in um, window-relative + WTx/1K labels) for local figure
assembly. Window = same pick as 07 (A2 core 6, 500 um, multi-FOV): x0, y0 passed explicitly."""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md

import sys
from pathlib import Path
import pandas as pd, geopandas as gpd
from shapely import affinity
E = Path(SAHA_DATA_DIR, "analysis/E_pros_depth"); OUT = E / "out/a1/spatial"
EX = f"{SAHA_DATA_DIR}/release_v2/export"; PX = 0.12031
slide, x0, y0, W = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
lab = pd.read_parquet(OUT / "spatial_labels_wtx_vs_1k.parquet")
shp = gpd.read_parquet(f"{EX}/SAHA_CosMx_PROS_{slide}.zarr/shapes/rna_cell_boundaries/shapes.parquet")
shp.index = slide + "_" + shp["cell"].astype(str)
b = shp.cx[(x0 - 20) / PX:(x0 + W + 20) / PX, (y0 - 20) / PX:(y0 + W + 20) / PX]
g = gpd.GeoDataFrame(b[[]].join(lab[["ref_type", "type_1k", "ref_state", "state_1k"]], how="inner"),
                     geometry=[affinity.affine_transform(p, [PX, 0, 0, PX, -x0, -y0]) for p in b.geometry], crs=None)
g = g[g.index.isin(lab.index)]
g.attrs = {}
out = OUT / f"window_{slide}_x{x0:.0f}_y{y0:.0f}_W{W:.0f}.parquet"
g.to_parquet(out); print(len(g), "cells ->", out)

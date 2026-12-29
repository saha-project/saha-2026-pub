"""Map CONCH/LazySlide tiles into the CosMx 'global' frame of the release stores (Cayuga).
Read-only on sources. Per slide writes <out>/<slide>.tiles.parquet and <slide>.cells.parquet.
A_full (H&E full-res px -> store global px) = stored he_* image affine @ inv(crop translation);
the crop offset is recovered by matching the release registration JSON (match_reg.py, exact to 1e-16).
Usage: 01_map_tiles_cayuga.py TILES.pq slide_affines.json OUTDIR
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import json, sys, warnings, logging
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
from spatialdata import read_zarr
from spatialdata.transformations import get_transformation

R = f"{SAHA_DATA_DIR}/release_v1/"
UM = 0.12028  # CosMx global px (register_he_object.UM_PER_GLOBAL_PX)
tiles, aff, out = pd.read_parquet(sys.argv[1]), json.load(open(sys.argv[2])), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
summ = []
for slide, a in aff.items():
    A = np.array(a["A_full"])
    sd = read_zarr(R + a["store"] + ".zarr")
    t = sd.tables["table"]; obs = t.obs
    g = sd.shapes["cells"]
    M = get_transformation(g, "global").to_affine_matrix(("x", "y"), ("x", "y"))
    c = g.geometry.centroid; xy = np.c_[c.x.values, c.y.values, np.ones(len(g))] @ M.T
    ik = t.uns["spatialdata_attrs"]["instance_key"]
    pos = pd.Series(np.arange(len(g)), index=g.index.astype(str))
    ii = pos.reindex(obs[ik].astype(str)).values
    ok = ~np.isnan(ii); ii = ii[ok].astype(int)
    cells = pd.DataFrame({"x_um": xy[ii, 0] * UM, "y_um": xy[ii, 1] * UM,
                          "fov": obs["fov"].values[ok], "lineage": obs["cell_type_broad"].astype(str).values[ok],
                          "cx_glob_obs": obs["CenterX_global_px"].values[ok] if "CenterX_global_px" in obs else np.nan})
    tl = tiles[tiles.Slide == slide].copy()
    # tile x,y = top-left in H&E level-0 px; stride 256 px -> centre at +128
    p = np.c_[tl.x.values + 128, tl.y.values + 128, np.ones(len(tl))] @ A.T
    tl["x_um"], tl["y_um"] = p[:, 0] * UM, p[:, 1] * UM
    tl[["tile_id", "Slide", "leiden", "leiden_spatial", "x", "y", "x_um", "y_um"]].to_parquet(out / f"{slide}.tiles.parquet")
    cells.to_parquet(out / f"{slide}.cells.parquet")
    summ.append(dict(slide=slide, store=a["store"], element=a["element"], n_tiles=len(tl), n_cells=len(cells),
                     n_fov=cells.fov.nunique(), cell_unmatched=int((~ok).sum())))
    print(summ[-1], flush=True)
pd.DataFrame(summ).to_csv(out / "map_summary.csv", index=False)

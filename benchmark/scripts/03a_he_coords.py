"""Step 3a: cell -> same-section H&E (original SVS, 0.2476 um/px) coordinates + visual registration QC.
Export H&E level 0 = SVS level 1 (4x). The export image carries an affine (input c,y,x pixels -> output c,x,y global
CosMx pixels). Cell centres come from the RNA table obsm[global] (global CosMx px, as used for RNA<->protein matching).
Output: out/he_coords.parquet (rna_cell, slide, svs_x, svs_y), out/qc/he_registration_<slide>.png
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import json, os, numpy as np, pandas as pd, zarr, anndata as ad, openslide
from anndata.experimental import read_elem
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
EX = f"{SAHA_DATA_DIR}/release_v2/export"
HE = f"{SAHA_DATA_DIR}/release_v2/he"
O = f"{SAHA_DATA_DIR}/analysis/I_depth_benchmark/out"
os.makedirs(f"{O}/qc", exist_ok=True)
cells = pd.read_parquet(f"{O}/cells.parquet", columns=["slide", "ref_type"])
rows = []
for s in ["A2", "A3"]:
    z = zarr.open_group(f"{EX}/SAHA_CosMx_PROS_{s}.zarr", mode="r")
    obs = read_elem(z["tables/rna/obs"]); g = read_elem(z["tables/rna/obsm/global"])
    g = np.asarray(g, dtype=float)
    names = [f"{s}_{c}" for c in obs["cell"].astype(str)]
    att = z["images/he_same_section"].attrs.asdict()
    ms = att["multiscales"][0]["coordinateTransformations"] if "multiscales" in att else att["ome"]["multiscales"][0]["coordinateTransformations"]
    A = np.array(ms[0]["affine"], dtype=float)
    assert A.shape == (3, 4), A.shape  # rows (c,x,y), cols (c,y,x,1)
    M = A[1:, 1:3]; b = A[1:, 3]
    # global (x, y) = M @ (y_he, x_he) + b  ->  (y_he, x_he) = M^-1 ((x, y) - b)
    yx = np.linalg.solve(M, (g[:, :2] - b).T).T
    svs_x, svs_y = yx[:, 1] * 4.0, yx[:, 0] * 4.0
    d = pd.DataFrame({"rna_cell": names, "slide": s, "svs_x": svs_x, "svs_y": svs_y,
                      "gx": g[:, 0], "gy": g[:, 1],
                      "cx_obs": obs.get("CenterX_global_px"), "cy_obs": obs.get("CenterY_global_px")})
    print(s, "cells", len(d), "| obsm global vs CenterX/Y obs max abs diff:",
          float(np.nanmax(np.abs(d.gx - d.cx_obs))) if d.cx_obs is not None else "n/a",
          float(np.nanmax(np.abs(d.gy - d.cy_obs))) if d.cy_obs is not None else "n/a")
    o = openslide.OpenSlide(f"{HE}/PROS_{s}_same_slide_H&E.svs")
    W, H = o.dimensions
    inb = d.svs_x.between(0, W) & d.svs_y.between(0, H)
    print(s, "svs dims", (W, H), "| cells inside image:", round(inb.mean(), 4))
    rows.append(d)
    # QC montage: 12 random resolved cells, 112 um window at level 0 (452 px), cross = cell centre, dots = neighbours
    rng = np.random.default_rng(0)
    pick = d[inb & d.rna_cell.isin(cells.index[cells.ref_type != "Unresolved"])].sample(12, random_state=0)
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    half = 226
    for ax, (_, r) in zip(axes.ravel(), pick.iterrows()):
        x0, y0 = int(r.svs_x) - half, int(r.svs_y) - half
        im = np.asarray(o.read_region((x0, y0), 0, (2 * half, 2 * half)).convert("RGB"))
        ax.imshow(im)
        nb = d[(d.svs_x - r.svs_x).abs().lt(half) & (d.svs_y - r.svs_y).abs().lt(half)]
        ax.scatter(nb.svs_x - x0, nb.svs_y - y0, s=6, c="cyan", linewidths=0)
        ax.plot([half], [half], "r+", ms=14, mew=2)
        tt = str(cells["ref_type"].get(r.rna_cell, "")); ax.set_title(f"{r.rna_cell} {tt[:18]}", fontsize=7); ax.axis("off")
    fig.suptitle(f"{s}: same-section H&E, 112 um windows; red + = cell centre, cyan = neighbouring cell centres")
    fig.tight_layout(); fig.savefig(f"{O}/qc/he_registration_{s}.png", dpi=110); plt.close(fig)
out = pd.concat(rows, ignore_index=True)
out[["rna_cell", "slide", "svs_x", "svs_y"]].to_parquet(f"{O}/he_coords.parquet")
print("matched to cell table:", out.rna_cell.isin(cells.index).sum(), "of", len(cells))

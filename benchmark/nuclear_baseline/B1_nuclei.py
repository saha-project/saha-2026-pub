"""B1. Per-cell nuclear morphology on the depth-tier same-section H&E (PROS A2/A3) for the Task 3 nuclear baseline.

CellViT is not installed on Cayuga and the Fig S7D CellViT run was done externally (Rendeiro lab, LazySlide), so nuclei are
segmented with Cellpose 3 'nuclei' on the hematoxylin channel (Ruifrok-Johnston deconvolution, same matrix as 03c_embed.py).
Per TMA core (crops from B0_crops.py: level-0 region spanning the core's cells +30 um, 2x mean-pooled to 0.495 um/px): segment, regionprops.
Each benchmark cell (refined H&E coordinate, he_index) gets the nucleus whose mask contains it, else the nearest nucleus
centroid within 6 um, else no nucleus (flag). Features (um units): area, perimeter, major/minor axis, eccentricity, solidity,
extent, hematoxylin mean/sd/max, eosin mean, RGB mean, offset from cell point, plus nuclei within 20 um and their mean area.
Usage: python B1_nuclei.py [--test]   (test: first core of A2 only)
Output: N_optional/out/nuclear_features.csv.gz (index rna_cell), nuclei_qc.csv
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import argparse, os, time, numpy as np, pandas as pd
from cellpose import models
from skimage.measure import regionprops_table
from scipy.spatial import cKDTree

O = f"{SAHA_DATA_DIR}/analysis/N_optional/out"; os.makedirs(O, exist_ok=True)
UM0 = 0.2476; DS = 2; UM = UM0 * DS
_HED = np.linalg.inv(np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]]))
ap = argparse.ArgumentParser(); ap.add_argument("--test", action="store_true"); a = ap.parse_args()

idx = pd.read_csv(f"{O}/cells.csv.gz")  # from B0_crops.py
model = models.Cellpose(gpu=True, model_type="nuclei")
feats, qc = [], []
t0 = time.time()
for s in ["A2", "A3"]:
    cores = idx[idx.slide == s].groupby("core_id")
    for k, (core, g) in enumerate(cores):
        if a.test and k > 0:
            break
        c = np.load(f"{O}/crops/{s}__{core}.npz"); x0, y0 = int(c["x0"]), int(c["y0"])
        rgb = np.clip(c["rgb"].astype(np.float32) / 255.0, 1 / 255, 1)
        od = -np.log(np.clip(rgb, 1e-6, 1)); hed = (od.reshape(-1, 3) @ _HED).reshape(rgb.shape)
        hema, eos = hed[..., 0], hed[..., 1]
        img = np.clip(hema / max(np.quantile(hema, 0.995), 1e-6), 0, 1).astype(np.float32)
        masks = model.eval(img, diameter=15, channels=[0, 0])[0]
        p = pd.DataFrame(regionprops_table(masks, intensity_image=np.dstack([hema, eos, rgb]),
                         properties=["label", "centroid", "area", "perimeter", "major_axis_length", "minor_axis_length",
                                     "eccentricity", "solidity", "extent", "intensity_mean", "intensity_max"]))
        hs = pd.Series(hema.ravel()).groupby(masks.ravel()).std().drop(0, errors="ignore")
        p["h_sd"] = p.label.map(hs).values
        p = p.rename(columns={"centroid-0": "cy", "centroid-1": "cx", "intensity_mean-0": "h_mean", "intensity_mean-1": "e_mean",
                              "intensity_mean-2": "r_mean", "intensity_mean-3": "g_mean", "intensity_mean-4": "b_mean",
                              "intensity_max-0": "h_max"})
        p = p[["label", "cy", "cx", "area", "perimeter", "major_axis_length", "minor_axis_length", "eccentricity", "solidity",
               "extent", "h_mean", "h_sd", "h_max", "e_mean", "r_mean", "g_mean", "b_mean"]].set_index("label")
        for c in ["area"]:
            p[c] *= UM * UM
        for c in ["perimeter", "major_axis_length", "minor_axis_length"]:
            p[c] *= UM
        # cell point in pooled pixels
        px = (g.svs_x_ref.values - x0) / DS; py = (g.svs_y_ref.values - y0) / DS
        ix = np.clip(px.astype(int), 0, masks.shape[1] - 1); iy = np.clip(py.astype(int), 0, masks.shape[0] - 1)
        lab = masks[iy, ix].astype(int)
        cen = p[["cx", "cy"]].values
        if len(p):
            t = cKDTree(cen)
            d, j = t.query(np.c_[px, py])
            near = np.where(d * UM <= 6, p.index.values[j], 0)
            lab = np.where(lab > 0, lab, near)
            cnt = t.query_ball_point(np.c_[px, py], 20 / UM)
            n20 = np.array([len(c) for c in cnt]); a20 = np.array([p.area.values[c].mean() if len(c) else np.nan for c in cnt])
        else:
            lab[:] = 0; n20 = np.zeros(len(g)); a20 = np.full(len(g), np.nan)
        f = p.reindex(lab).reset_index(drop=True)
        f["offset_um"] = np.hypot(f.cx.values - px, f.cy.values - py) * UM
        f = f.drop(columns=["cx", "cy"])
        f["has_nucleus"] = (lab > 0).astype(float); f["n_nuc_20um"] = n20; f["mean_nuc_area_20um"] = a20
        f.index = g.rna_cell.values
        feats.append(f)
        qc.append(dict(slide=s, core=core, cells=len(g), nuclei=len(p), cells_in_mask=int((masks[iy, ix] > 0).sum()),
                       cells_with_nucleus=int((lab > 0).sum()), median_nuc_area_um2=float(p.area.median()) if len(p) else np.nan,
                       px=f"{masks.shape}", sec=round(time.time() - t0, 1)))
        print(qc[-1], flush=True)
    if a.test:
        break
F = pd.concat(feats); F.index.name = "rna_cell"
pd.DataFrame(qc).to_csv(f"{O}/nuclei_qc{'_test' if a.test else ''}.csv", index=False)
F.to_csv(f"{O}/nuclear_features{'_test' if a.test else ''}.csv.gz")
print(F.describe().T.round(3).to_string()); print("ok", len(F))

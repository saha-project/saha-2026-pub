"""Step 3b: per-FOV refinement of cell -> same-section H&E coordinates (2026-11-20).

The export carries one global affine per slide; the original registration was per FOV. The QC montage showed A2
centred on nuclei but A3 offset by a few um. For each (slide, FOV) we search integer shifts (+/- 12 um, 0.5 um step)
that maximise mean hematoxylin (colour deconvolution) at the cell centres, on the H&E read at 0.5 um/px.
A shift is applied only if it raises the score by > 3 SD of the shift-score surface's noise floor (else 0).
Outputs: out/he_coords_refined.parquet (adds svs_x_ref, svs_y_ref, fov shift), out/qc/he_fov_shifts.csv,
out/qc/he_registration_refined_<slide>.png
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import numpy as np, pandas as pd, openslide
from scipy.ndimage import gaussian_filter, map_coordinates
from skimage.color import rgb2hed
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HE = f"{SAHA_DATA_DIR}/release_v2/he"
O = f"{SAHA_DATA_DIR}/analysis/I_depth_benchmark/out"
DS = 2                      # read level 0 (0.2476 um/px), downsample x2 -> ~0.5 um/px
MAXS = 24                   # +/- 24 px at 0.5 um = +/- 12 um
xy = pd.read_parquet(f"{O}/he_coords.parquet").set_index("rna_cell")
cells = pd.read_parquet(f"{O}/cells.parquet", columns=["slide", "fov", "ref_type"])
d = cells.join(xy[["svs_x", "svs_y"]])
rows, out = [], []
for s in ["A2", "A3"]:
    o = openslide.OpenSlide(f"{HE}/PROS_{s}_same_slide_H&E.svs")
    for fov, g in d[d.slide == s].groupby("fov"):
        if len(g) < 30:
            rows.append(dict(slide=s, fov=fov, n=len(g), dx_um=0.0, dy_um=0.0, gain_sd=np.nan, applied=False, note="few cells"))
            out.append(g.assign(svs_x_ref=g.svs_x, svs_y_ref=g.svs_y)); continue
        pad = (MAXS + 8) * DS
        x0, y0 = int(g.svs_x.min()) - pad, int(g.svs_y.min()) - pad
        w, h = int(g.svs_x.max()) + pad - x0, int(g.svs_y.max()) + pad - y0
        im = np.asarray(o.read_region((x0, y0), 0, (w, h)).convert("RGB"))[::DS, ::DS]
        H = gaussian_filter(rgb2hed(im)[..., 0], 1.0)
        cx, cy = (g.svs_x.values - x0) / DS, (g.svs_y.values - y0) / DS
        sh = np.arange(-MAXS, MAXS + 1)
        S = np.empty((len(sh), len(sh)))
        for i, dy in enumerate(sh):
            for j, dx in enumerate(sh):
                S[i, j] = map_coordinates(H, [cy + dy, cx + dx], order=1, mode="nearest").mean()
        i0 = MAXS
        bi, bj = np.unravel_index(S.argmax(), S.shape)
        noise = np.std(S - gaussian_filter(S, 2)) + 1e-12
        gain = (S[bi, bj] - S[i0, i0]) / noise
        on_edge = bi in (0, len(sh) - 1) or bj in (0, len(sh) - 1)
        apply = gain > 3 and not on_edge
        dyp, dxp = (sh[bi], sh[bj]) if apply else (0, 0)
        rows.append(dict(slide=s, fov=fov, n=len(g), dx_um=dxp * DS * 0.2476, dy_um=dyp * DS * 0.2476,
                         best_dx_um=sh[bj] * DS * 0.2476, best_dy_um=sh[bi] * DS * 0.2476,
                         gain_sd=gain, on_edge=on_edge, applied=apply, note=""))
        out.append(g.assign(svs_x_ref=g.svs_x + dxp * DS, svs_y_ref=g.svs_y + dyp * DS))
    print(s, "done", flush=True)
F = pd.DataFrame(rows); F.to_csv(f"{O}/qc/he_fov_shifts.csv", index=False)
R = pd.concat(out)
R[["slide", "fov", "svs_x", "svs_y", "svs_x_ref", "svs_y_ref"]].to_parquet(f"{O}/he_coords_refined.parquet")
for s, f in F.groupby("slide"):
    mag = np.hypot(f.best_dx_um, f.best_dy_um)
    print(s, "FOVs", len(f), "| applied", int(f.applied.sum()), "| best-shift magnitude um median",
          round(float(mag.median()), 2), "IQR", [round(float(q), 2) for q in mag.quantile([.25, .75])],
          "| on edge", int(f.on_edge.fillna(False).sum()))
assert len(R) == len(d)

# refined QC montage (same picks as 03a: random_state 0 among resolved cells)
for s in ["A2", "A3"]:
    o = openslide.OpenSlide(f"{HE}/PROS_{s}_same_slide_H&E.svs")
    r_s = R[R.slide == s]
    pick = r_s[r_s.ref_type != "Unresolved"].sample(12, random_state=0)
    fig, axes = plt.subplots(3, 4, figsize=(12, 9)); half = 226
    for ax, (cid, r) in zip(axes.ravel(), pick.iterrows()):
        x0, y0 = int(r.svs_x_ref) - half, int(r.svs_y_ref) - half
        ax.imshow(np.asarray(o.read_region((x0, y0), 0, (2 * half, 2 * half)).convert("RGB")))
        nb = r_s[(r_s.svs_x_ref - r.svs_x_ref).abs().lt(half) & (r_s.svs_y_ref - r.svs_y_ref).abs().lt(half)]
        ax.scatter(nb.svs_x_ref - x0, nb.svs_y_ref - y0, s=6, c="cyan", linewidths=0)
        ax.plot([half], [half], "r+", ms=14, mew=2)
        ax.set_title(f"{cid} {str(r.ref_type)[:18]}", fontsize=7); ax.axis("off")
    fig.suptitle(f"{s} after per-FOV refinement; red + = cell centre, cyan = neighbouring cell centres")
    fig.tight_layout(); fig.savefig(f"{O}/qc/he_registration_refined_{s}.png", dpi=110); plt.close(fig)
print("written")

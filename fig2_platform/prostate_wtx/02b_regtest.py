SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
# Quick registration-only check of 02_cosmx_vs_xenium.register (no labels needed); writes overlay PNGs.
import importlib.util, numpy as np, anndata as ad, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.spatial import cKDTree
W = Path(f"{SAHA_DATA_DIR}/analysis/E_pros_depth")
spec = importlib.util.spec_from_file_location("a2", W / "scripts/02_cosmx_vs_xenium.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
(W / "out/a2").mkdir(parents=True, exist_ok=True)
for s in ["A2", "A3"]:
    c = ad.read_zarr(f"{m.EX}/SAHA_CosMx_PROS_{s}.zarr/tables/rna")
    cxy = c.obsm["global"].astype(float) * m.PX
    print(s, "max local", c.obs.CenterX_local_px.max(), c.obs.CenterY_local_px.max())
    x = ad.read_zarr(f"{m.XR}/SAHA_XR_PROS_{s}.zarr/tables/table")
    xxy = np.asarray(x.obsm["spatial"], float); print(" xen range", xxy.min(0), xxy.max(0))
    T, d = m.register(cxy, xxy); print(s, d, "\n", T)
    xr = (np.c_[xxy, np.ones(len(xxy))] @ T.T)[:, :2]
    boxes = m.fov_boxes(c.obs, c.obsm["global"].astype(float))
    f = m.in_boxes(xr, boxes); dd, _ = cKDTree(cxy).query(xr[f >= 0])
    print(" in-fov xen", (f >= 0).sum(), "frac within 15um", (dd <= 15).mean(), "median nn", np.median(dd))
    gc, _ = m.geometric_cores(cxy); print(" geometric cores", len(set(gc)) - 1)
    if s == "A2":
        print(" ARI vs Core_ID", m.a1.ARI(c.obs.Core_ID.astype(str), gc) if hasattr(m.a1,'ARI') else None)
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.scatter(xr[::20, 0], xr[::20, 1], s=0.2, c="tab:red", alpha=.4, label="Xenium (registered)")
    ax.scatter(cxy[::10, 0], cxy[::10, 1], s=0.2, c="tab:blue", alpha=.4, label="CosMx RNA")
    for _, b in boxes.iterrows():
        ax.add_patch(plt.Rectangle((b.xmin, b.ymin), b.xmax - b.xmin, b.ymax - b.ymin, fill=False, lw=.3))
    ax.set_aspect("equal"); ax.legend(markerscale=20); fig.savefig(W / f"out/a2/{s}_registration_overlay.png", dpi=150)

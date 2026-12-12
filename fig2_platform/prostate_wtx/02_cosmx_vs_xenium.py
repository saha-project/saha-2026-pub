#!/usr/bin/env python
"""Analysis 2: CosMx 19K vs Xenium Prime 5K on the same TMA blocks (PROS A2, A3).

The Xenium section is a different (serial) section of the same block as the CosMx slide.
Xenium cells are registered directly to the CosMx RNA frame by cell-density image
registration (8 dihedral orientations x FFT translation, then ECC affine at 10 um/px):
neither run shares an H&E section with the other, so composing through H&E would need a
serial-vs-same H&E registration that does not exist. Core-level accuracy is the goal.

Cores: A2 uses the AtoMx Core_ID; A3 (Core_ID all-null) uses geometric cores =
connected components of the CosMx cell-occupancy mask, checked against A2's Core_ID.
Xenium cells are only counted inside the CosMx FOV footprint of each core, so both
platforms see the same tissue area (modulo serial-section offset).
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import importlib.util, json
from pathlib import Path
import anndata as ad, numpy as np, pandas as pd, scanpy as sc, scipy.sparse as sp
import cv2
from scipy import ndimage as ndi
from scipy.stats import spearmanr, pearsonr
from scipy.spatial.distance import jensenshannon

W = Path(f"{SAHA_DATA_DIR}/analysis/E_pros_depth")
EX = f"{SAHA_DATA_DIR}/release_v2/export"
XR = f"{SAHA_DATA_DIR}/release_v2/zarr"
OUT = W / "out" / "a2"
PX = 0.12031
FOV_PX = 4256  # CosMx FOV edge in px (checked against max local coordinate below)

spec = importlib.util.spec_from_file_location("a1", W / "scripts/01_insilico_1k.py")
a1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(a1)

def transfer(Cc, labels, Xc, n_ref=150000, k=15):
    """kNN label transfer CosMx -> Xenium on shared genes; returns labels, vote fraction."""
    from sklearn.decomposition import PCA
    from sklearn.neighbors import KNeighborsClassifier
    def prep(M):
        M = sp.csr_matrix(M, dtype=np.float32)
        tot = np.asarray(M.sum(1)).ravel(); tot[tot == 0] = 1
        L = sp.diags(1e3 / tot) @ M; L.data = np.log1p(L.data)
        L = L.toarray(); mu, sd = L.mean(0), L.std(0); sd[sd == 0] = 1
        return np.clip((L - mu) / sd, -10, 10)
    rng = np.random.default_rng(0)
    ok = pd.notna(labels) & (labels != "nan") & (labels != "Unresolved")  # train on resolved types only
    ref = rng.choice(np.where(ok)[0], size=min(n_ref, ok.sum()), replace=False)
    Zc = prep(Cc[ref]); pca = PCA(30, random_state=0).fit(Zc)
    knn = KNeighborsClassifier(k, n_jobs=8).fit(pca.transform(Zc), labels[ref])
    Zx = pca.transform(prep(Xc))
    pr = knn.predict_proba(Zx)
    return knn.classes_[pr.argmax(1)], pr.max(1)


def raster(xy, origin, shape, res, sigma=1.5):
    ij = ((xy - origin) / res).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < shape[1]) & (ij[:, 1] < shape[0])
    im = np.zeros(shape, np.float32)
    np.add.at(im, (ij[ok, 1], ij[ok, 0]), 1)
    return ndi.gaussian_filter(im, sigma)


def dihedral(xy, k):
    x, y = xy[:, 0], xy[:, 1]
    r = [np.c_[x, y], np.c_[-y, x], np.c_[-x, -y], np.c_[y, -x]][k % 4]
    return r * np.array([-1, 1]) if k >= 4 else r


def register(xc, xx, res=10.0):
    """Return 3x3 affine mapping Xenium um -> CosMx um, plus diagnostics."""
    best = None
    for k in range(8):
        d = dihedral(xx, k)
        # centre both clouds, rasterise on a common canvas, FFT cross-correlate
        cc, cd = xc.mean(0), d.mean(0)
        ext = np.ceil(max(np.ptp(xc, 0).max(), np.ptp(d, 0).max()) * 1.3 / res).astype(int)
        shape = (ext, ext); o_c = cc - ext * res / 2; o_d = cd - ext * res / 2
        A = raster(xc, o_c, shape, res, 3); B = raster(d, o_d, shape, res, 3)
        A = (A > A.max() * 0.02).astype(np.float32); B = (B > B.max() * 0.02).astype(np.float32)
        F = np.fft.ifft2(np.fft.fft2(A) * np.conj(np.fft.fft2(B))).real
        iy, ix = np.unravel_index(F.argmax(), F.shape)
        sy = iy if iy < ext / 2 else iy - ext; sx = ix if ix < ext / 2 else ix - ext
        score = F.max() / np.sqrt(A.sum() * B.sum())
        t = cc - cd + np.array([sx, sy]) * res
        if best is None or score > best[0]:
            best = (score, k, t)
        print(f"   dihedral {k}: score {score:.3f}", flush=True)
    score, k, t = best
    # dihedral as a matrix
    M = dihedral(np.eye(2), k).T  # columns = images of basis vectors
    T0 = np.eye(3); T0[:2, :2] = M; T0[:2, 2] = t
    # ECC affine refinement on blurred densities, CosMx footprint as mask
    xy0 = (np.c_[xx, np.ones(len(xx))] @ T0.T)[:, :2]
    lo = np.minimum(xc.min(0), xy0.min(0)) - 200; hi = np.maximum(xc.max(0), xy0.max(0)) + 200
    shape = tuple(np.ceil((hi - lo) / res).astype(int)[::-1])
    A = raster(xc, lo, shape, res, 2); B = raster(xy0, lo, shape, res, 2)
    A /= A.max(); B /= B.max()
    mask = (ndi.binary_dilation(A > 0.02, iterations=5)).astype(np.uint8)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        ecc, warp = cv2.findTransformECC(A, B, warp, cv2.MOTION_AFFINE,
                                         (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 500, 1e-6),
                                         mask, 5)
    except cv2.error as e:
        print("   ECC failed:", e); ecc = np.nan
    # warp maps template(A) px -> input(B) px; we need B(xenium) -> A(cosmx): invert
    Wm = np.vstack([warp, [0, 0, 1]]).astype(float)
    Winv = np.linalg.inv(Wm)
    S = np.array([[1 / res, 0, -lo[0] / res], [0, 1 / res, -lo[1] / res], [0, 0, 1]])
    T = np.linalg.inv(S) @ Winv @ S @ T0
    return T, dict(dihedral=int(k), fft_score=float(score), ecc=float(ecc),
                   scale=float(np.sqrt(abs(np.linalg.det(T[:2, :2])))))


def fov_boxes(obs, gxy):
    """FOV origin from global - local (y flipped), per fov; returns um boxes."""
    x0 = gxy[:, 0] - obs.CenterX_local_px.values
    y0 = gxy[:, 1] + obs.CenterY_local_px.values
    df = pd.DataFrame({"fov": obs.fov.values, "x0": x0, "y0": y0}).groupby("fov").median()
    return pd.DataFrame({"xmin": df.x0 * PX, "xmax": (df.x0 + FOV_PX) * PX,
                         "ymin": (df.y0 - FOV_PX) * PX, "ymax": df.y0 * PX})


def in_boxes(xy, boxes):
    """Return fov id per point (or -1)."""
    out = np.full(len(xy), -1)
    for f, b in boxes.iterrows():
        m = (xy[:, 0] >= b.xmin) & (xy[:, 0] < b.xmax) & (xy[:, 1] >= b.ymin) & (xy[:, 1] < b.ymax)
        out[m & (out < 0)] = f
    return out


def geometric_cores(xy, res=20.0, close_um=120, min_cells=500):
    lo = xy.min(0) - 500
    shape = tuple(np.ceil((xy.max(0) + 500 - lo) / res).astype(int)[::-1])
    occ = raster(xy, lo, shape, res, 0) > 0
    occ = ndi.binary_closing(occ, iterations=int(close_um / res))
    occ = ndi.binary_fill_holes(occ)
    lab, n = ndi.label(occ)
    ij = ((xy - lo) / res).astype(int)
    c = lab[ij[:, 1], ij[:, 0]]
    vc = pd.Series(c).value_counts()
    keep = vc[(vc >= min_cells) & (vc.index > 0)].index
    # order cores top-left -> bottom-right for stable names
    cen = pd.DataFrame(xy).groupby(c).mean().loc[keep]
    order = cen.sort_values([1, 0]).index
    names = {k: f"gc{i + 1:02d}" for i, k in enumerate(order)}
    return np.array([names.get(v, "none") for v in c]), (lab, lo, res, names)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cl = pd.read_parquet(W / "out/a1/cell_labels.parquet").join(pd.read_parquet(W / "out/a1/ref_types.parquet"))
    summary = {}
    allcore = []
    pb_rows = []
    per_cores_total = {}
    for s, cass in [("A2", "A2"), ("A3", "A3")]:
        print("=== slide", s, flush=True)
        c = ad.read_zarr(f"{EX}/SAHA_CosMx_PROS_{s}.zarr/tables/rna")
        c.obs_names = [f"{s}_{i}" for i in c.obs["cell"].astype(str)]
        g = c.obsm["global"].astype(float)
        assert np.abs(g[:, 0] - c.obs.CenterX_global_px.values).max() < 1, "obsm global != CenterX_global_px"
        print("  max local px", c.obs.CenterX_local_px.max(), c.obs.CenterY_local_px.max(), flush=True)
        boxes = fov_boxes(c.obs, g)
        cxy = g * PX
        keep = c.obs_names.isin(cl.index)
        c = c[keep].copy(); cxy = cxy[keep]
        c.obs["major"] = cl.loc[c.obs_names, "ref_type"].astype(str).values

        x = ad.read_zarr(f"{XR}/SAHA_XR_PROS_{s}.zarr/tables/table")
        xxy = np.asarray(x.obsm["spatial"], float)
        print("  xenium", x.shape, "xy range", xxy.min(0), xxy.max(0), flush=True)
        x = x[np.asarray(x.obs.total_counts) >= 20].copy(); xxy = np.asarray(x.obsm["spatial"], float)

        T, diag = register(cxy, xxy)
        print("  registration", diag, flush=True)
        xr = (np.c_[xxy, np.ones(len(xxy))] @ T.T)[:, :2]
        np.save(OUT / f"{s}_xenium_to_cosmx_um_affine.npy", T)

        # cores
        if s == "A2":
            core_c = c.obs.Core_ID.astype(str).values
            gc, (lab, lo, res, names) = geometric_cores(cxy)
            ct = pd.crosstab(core_c, gc)
            purity = (ct.max(1) / ct.sum(1))
            diag["A2_geomcore_vs_CoreID_ARI"] = float(a1.ARI(core_c, gc))
            diag["A2_geomcore_n"] = int(len(set(gc)) - ("none" in gc))
            diag["A2_CoreID_purity_median"] = float(purity.median())
            # assign xenium cells to Core_ID via nearest CosMx cell (<=30 um)
            from scipy.spatial import cKDTree
            d, nn = cKDTree(cxy).query(xr, k=1)
            core_x = np.where(d <= 30, core_c[nn], "none")
        else:
            core_c, (lab, lo, res, names) = geometric_cores(cxy)
            ij = ((xr - lo) / res).astype(int)
            ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < lab.shape[1]) & (ij[:, 1] < lab.shape[0])
            core_x = np.full(len(xr), "none", dtype=object)
            core_x[ok] = [names.get(v, "none") for v in lab[ij[ok, 1], ij[ok, 0]]]
            core_x = core_x.astype(str)
        per_cores_total[s] = len(set(core_c) - {"none", "nan"})
        fov_x = in_boxes(xr, boxes)
        inside = (fov_x >= 0) & (core_x != "none")
        diag["xenium_cells_total"] = int(len(xr)); diag["xenium_cells_in_cosmx_fovs"] = int(inside.sum())
        # registration QC: fraction of Xenium cells inside FOVs that sit within 15 um of a CosMx cell
        from scipy.spatial import cKDTree
        dd, _ = cKDTree(cxy).query(xr[fov_x >= 0], k=1)
        diag["frac_xen_in_fov_within_15um_of_cosmx_cell"] = float((dd <= 15).mean())
        diag["median_nn_dist_um_xen_to_cosmx"] = float(np.median(dd))
        summary[s] = diag

        # Xenium cell types by kNN label transfer of the curated CosMx 19K reference types
        # over shared genes (each platform normalised and z-scored on its own; PCA fitted
        # on CosMx, Xenium projected). This imposes the CosMx taxonomy on Xenium on purpose:
        # composition agreement is only meaningful on a common label set.
        xg = list(x.var_names)
        xa = ad.AnnData(X=sp.csr_matrix(x.X), obs=pd.DataFrame(index=[f"{s}_x{i}" for i in range(x.n_obs)]),
                        var=pd.DataFrame(index=xg))
        shared = sorted(set(xg) & set(c.var_names[c.var["kind"].astype(str) == "target"]))
        summary[s]["n_shared_genes"] = len(shared)
        Cc = c[:, shared].X.tocsr(); Xc = xa[:, shared].X.tocsr()
        xmaj, xconf = transfer(Cc, c.obs.major.values, Xc)
        summary[s]["transfer_median_confidence"] = float(np.median(xconf))
        c_area = c.obs["Area.um2"].values
        x_area = np.asarray(x.obs.cell_area, float)

        cores = sorted(set(core_c[core_c != "nan"]) & set(core_x[inside]) - {"none", "nan"})
        for k in cores:
            mc = core_c == k
            mx = inside & (core_x == k)
            if mc.sum() < 200 or mx.sum() < 200:
                continue
            pc = np.asarray(Cc[mc].sum(0)).ravel(); px = np.asarray(Xc[mx].sum(0)).ravel()
            ok = (pc + px) > 0
            rho = spearmanr(pc[ok], px[ok])[0]
            r_log = pearsonr(np.log1p(pc / pc.sum() * 1e6), np.log1p(px / px.sum() * 1e6))[0]
            pb_rows.append(pd.DataFrame({"slide": s, "core": k, "gene": shared, "cosmx": pc, "xenium": px}))
            cm_ = c.obs.major.values[mc]
            fc = pd.Series(cm_[cm_ != "Unresolved"]).value_counts(normalize=True)
            fx = pd.Series(xmaj[mx]).value_counts(normalize=True)
            cats = sorted(set(c.obs.major.values) - {"Unresolved"})
            fc = fc.reindex(cats, fill_value=0); fx = fx.reindex(cats, fill_value=0)
            allcore.append(dict(
                slide=s, core=k, n_cosmx=int(mc.sum()), n_xenium=int(mx.sum()),
                pseudobulk_spearman=rho, pseudobulk_pearson_logcpm=r_log,
                cosmx_shared_tx_per_cell=float(np.median(np.asarray(Cc[mc].sum(1)).ravel())),
                xenium_shared_tx_per_cell=float(np.median(np.asarray(Xc[mx].sum(1)).ravel())),
                cosmx_shared_tx_per_um2_cell=float(pc.sum() / c_area[mc].sum()),
                xenium_shared_tx_per_um2_cell=float(px.sum() / x_area[mx].sum()),
                cosmx_cell_area_median=float(np.median(c_area[mc])),
                xenium_cell_area_median=float(np.median(x_area[mx])),
                composition_pearson=float(pearsonr(fc, fx)[0]),
                composition_JSD=float(jensenshannon(fc, fx, base=2)),
                **{f"cosmx_frac_{t}": fc[t] for t in cats}, **{f"xenium_frac_{t}": fx[t] for t in cats}))
            print(f"  core {k}: n {mc.sum()}/{mx.sum()} rho {rho:.3f}", flush=True)

        # whole-slide sensitivity over shared genes (all cells, no FOV restriction for CosMx;
        # Xenium restricted to CosMx FOVs for an equal-area comparison)
        summary[s].update(dict(
            cosmx_cells=int(c.n_obs), xenium_cells_qc=int(x.n_obs),
            cosmx_tx_per_cell_all19k_median=float(np.median(c.obs.nCount_RNA)),
            xenium_tx_per_cell_all5k_median=float(np.median(np.asarray(x.obs.transcript_counts))),
            cosmx_shared_tx_per_cell_median=float(np.median(np.asarray(Cc.sum(1)).ravel())),
            xenium_shared_tx_per_cell_median=float(np.median(np.asarray(Xc.sum(1)).ravel())),
            xenium_shared_tx_per_cell_median_infov=float(np.median(np.asarray(Xc[fov_x >= 0].sum(1)).ravel())),
            cosmx_cell_area_median=float(np.median(c_area)), xenium_cell_area_median=float(np.median(x_area)),
            cosmx_cells_per_mm2_fov=float(c.n_obs / (len(boxes) * (FOV_PX * PX) ** 2 / 1e6)),
            xenium_cells_per_mm2_in_cosmx_fov=float((fov_x >= 0).sum() / (len(boxes) * (FOV_PX * PX) ** 2 / 1e6)),
        ))
        # per-gene detection on shared genes (mean counts per cell), whole slide
        gm = pd.DataFrame({"gene": shared, "cosmx_mean": np.asarray(Cc.mean(0)).ravel(),
                           "xenium_mean_infov": np.asarray(Xc[fov_x >= 0].mean(0)).ravel()})
        gm.to_csv(OUT / f"{s}_shared_gene_means.csv", index=False)
        summary[s]["slide_pseudobulk_spearman_infov"] = float(spearmanr(gm.cosmx_mean, gm.xenium_mean_infov)[0])
        pd.DataFrame({"x_um": xr[:, 0], "y_um": xr[:, 1], "core": core_x, "fov": fov_x,
                      "major": xmaj, "transfer_conf": xconf, "total_counts": np.asarray(x.obs.total_counts),
                      "area": x_area}).to_parquet(OUT / f"{s}_xenium_cells.parquet")
        pd.DataFrame({"x_um": cxy[:, 0], "y_um": cxy[:, 1], "core": core_c, "major": c.obs.major.values},
                     index=c.obs_names).to_parquet(OUT / f"{s}_cosmx_cells_core.parquet")

    per = pd.DataFrame(allcore)
    per.to_csv(OUT / "per_core_cosmx_vs_xenium.csv", index=False)
    pb = pd.concat(pb_rows); pb.to_parquet(OUT / "per_core_pseudobulk_shared_genes.parquet")
    # mismatched-core control: CosMx core i vs Xenium core j (i != j, same slide)
    ctrl = []
    for s, d in pb.groupby("slide"):
        piv_c = d.pivot(index="gene", columns="core", values="cosmx")
        piv_x = d.pivot(index="gene", columns="core", values="xenium")
        for i in piv_c.columns:
            for j in piv_x.columns:
                ctrl.append(dict(slide=s, cosmx_core=i, xenium_core=j, matched=i == j,
                                 rho=spearmanr(piv_c[i], piv_x[j])[0]))
    ctrl = pd.DataFrame(ctrl); ctrl.to_csv(OUT / "core_by_core_rho_matrix.csv", index=False)
    for s in summary:
        cs = ctrl[ctrl.slide == s]
        # core identification: does each CosMx core correlate best with its own Xenium core?
        top = cs.loc[cs.groupby("cosmx_core").rho.idxmax()]
        summary[s]["core_self_best_match_frac"] = float((top.cosmx_core == top.xenium_core).mean())
        summary[s]["rho_matched_median"] = float(cs[cs.matched].rho.median())
        summary[s]["rho_mismatched_median"] = float(cs[~cs.matched].rho.median())
        summary[s]["n_cores_compared"] = int((per.slide == s).sum())
        summary[s]["n_cores_cosmx"] = int(per_cores_total[s])
    json.dump(summary, open(OUT / "summary.json", "w"), indent=1, default=float)
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()

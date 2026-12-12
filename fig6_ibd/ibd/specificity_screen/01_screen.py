"""Specificity-controlled spatial screen: which genes track local immune infiltration beyond what any gene with the
same detection rate does?

HIT RULE (fixed before running):
  Axis = local immune-lineage fraction from cell labels (Myeloid + Plasma + T/NK + B cells / all cells), smoothed as in
  6F (25 um grid, 75 um Gaussian, tissue mask density > 0.1). No gene score.
  Two modes:
   'epi'  gene field = mean per-epithelial-cell expression (log-normalised counts summed over epithelial cells, smoothed,
          / smoothed epithelial density), on pixels with smoothed epithelial density >= 0.5 cells and epithelial fraction
          >= 0.25; covariates: log epithelial density, log mean epithelial nCount (per-pixel depth), epithelial fraction.
          Asks which genes epithelial cells raise where immune cells are dense.  PRIMARY.
   'all'  gene field = mean per-cell expression over all cells (/ smoothed cell density), all tissue pixels; covariates:
          log cell density, log mean nCount per cell, epithelial fraction, stromal (Mes+Endo+Neuron) fraction. Immune
          density itself is the axis, so immune-lineage marker genes are expected hits (composition, not specificity).
          [Amended after the first run, before any 'all'-mode result was interpreted: epithelial + stromal + immune
          fractions sum to ~1, so adjusting for epithelial and stromal fraction leaves no axis variance (all r ~ 0).
          'all' now adjusts for log cell density and log mean nCount only.]
  Per section: partial r of every screened gene with the axis given the covariates. Specificity = (r - median r of
  the gene's 20 detection-matched control genes) / IQR of those 20 r. Detection = fraction of cells (epi: of
  epithelial cells) with count > 0, pooled per dataset; controls = the 20 other screened genes nearest in
  log detection. Gene score per dataset = median specificity over sections.
  Screened genes: shared by cohort 2 CosMx 6K, Xenium 5K and cohort 1 CosMx 6K (2,551 shared set), detected in >= 1%
  of the relevant cells in all three.
  HIT (per mode): top 2% of gene score on BOTH cohort 2 CosMx 6K and Xenium 5K (same 4 blocks) AND gene score > 0 in
  cohort 1. Healthy reference (CosMx 1K, shared genes only) reported as support, not required.
  Permutation expectation: gene labels shuffled within detection deciles independently per dataset (1,000 shuffles);
  report expected hit count and P(>= observed).
Data: B_ibd/cache (coords, ct_major, section), IBD_Exploration h5ads (.X log-normalised, 2,551 genes; row order =
cache), nCount from mmp9_sources/spillover2_inputs.parquet; healthy: SAHA_ILE_RNA raw, log-normalised over its panel.
Label caveat (disease_replication/label_quality.csv): immune labels are weak on cohort 2 CosMx 6K and cohort 1, good on
Xenium 5K.
Outputs: per_section_r.parquet, gene_scores.csv, hits.csv, permutation.csv
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import os, sys
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from scipy.ndimage import gaussian_filter

ROOT = f"{SAHA_DATA_DIR}/2025_SAHA"
B = f"{ROOT}/Analysis/Cell_Resource_2026/B_ibd"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{B}/scripts")
import ifng_core as core

IMM = {"Myeloid", "Plasma", "T/NK", "B"}
STROM = {"Mesenchymal", "Endothelial", "Neuron"}
DSETS = {"C2_CosMx6K": "cosmx_c1_spatial", "C2_Xenium5K": "xenium_c1_spatial", "C1_CosMx6K": "cosmx_c2_spatial"}
NCTRL, TOP, MIN_DET = 20, 0.02, 0.01
rng = np.random.default_rng(0)


def lognorm(C):
    C = sp.csr_matrix(C, dtype=np.float32)
    tot = np.asarray(C.sum(1)).ravel(); tot[tot == 0] = 1
    C = sp.diags(1e4 / tot) @ C
    C.data = np.log1p(C.data)
    return C.tocsr()


def load():
    out, ncount = {}, pd.read_parquet(f"{B}/mmp9_sources/spillover2_inputs.parquet", columns=["cell", "dataset", "nCount"])
    for ds, f in DSETS.items():
        a = ad.read_h5ad(f"{ROOT}/Analysis/IBD_Exploration/outputs/{f}.h5ad", backed="r")
        X = sp.vstack([sp.csr_matrix(a.X[i:i + 50000]) for i in range(0, a.n_obs, 50000)]).tocsr()
        var = list(a.var_names); a.file.close()
        c = pd.read_parquet(f"{B}/cache/{ds}.parquet", columns=["cell", "section", "x_um", "y_um", "ct_major"])
        n = ncount[ncount.dataset == ds]
        assert (n.cell.to_numpy() == c.cell.to_numpy()).all() and X.shape[0] == len(c)
        out[ds] = dict(X=X, var=var, meta=c.assign(nCount=n.nCount.to_numpy()))
    a = ad.read_h5ad(f"{ROOT}/Data/preprocessed/h5ad/RNA/SAHA_ILE_RNA.h5ad", backed="r")
    R = sp.vstack([sp.csr_matrix(a.layers["raw"][i:i + 50000]) for i in range(0, a.n_obs, 50000)]).tocsr()
    var = list(a.var_names); a.file.close()
    c = pd.read_parquet(f"{B}/cache/SAHA_H_CosMx1K.parquet", columns=["cell", "section", "x_um", "y_um", "ct_major"])
    out["SAHA_H_CosMx1K"] = dict(X=lognorm(R), var=var, meta=c.assign(nCount=np.asarray(R.sum(1)).ravel()))
    return out


def section_r(X, meta, genes_idx, mode):
    S = core.Section(meta.reset_index(drop=True), "screen")
    m = S.mask
    ct = meta.ct_major.astype(str).to_numpy()
    sm = lambda w: core.smooth(core.raster(S.ix, S.iy, np.asarray(w, float), S.shape))
    dens = S.density
    imm, epi, stro = sm(np.isin(ct, list(IMM))), sm(ct == "Epithelial"), sm(np.isin(ct, list(STROM)))
    nc = meta.nCount.to_numpy(float)
    if mode == "epi":
        isepi = ct == "Epithelial"
        pix = m & (epi >= 0.5) & (epi / np.maximum(dens, 1e-9) >= 0.25)
        if pix.sum() < 200 or isepi.sum() < 300:
            return None
        norm = epi
        covs = [np.log(epi[pix]), np.log(sm(nc * isepi)[pix] / epi[pix] + 1), (epi / dens)[pix]]
        w = isepi.astype(np.float32)
    else:
        pix = m
        norm = dens
        covs = [np.log(dens[pix]), np.log(sm(nc)[pix] / dens[pix] + 1)]  # see amendment in docstring
        w = np.ones(len(ct), np.float32)
    axis = (imm / np.maximum(dens, 1e-9))[pix]
    Q = core.basis(covs)
    ar = core.resid(axis, Q)
    # gene fields: pixel-assignment matrix P (pixels x cells) @ X, smoothed per gene, / norm
    npx = S.shape[0] * S.shape[1]
    P = sp.csr_matrix((w, (S.iy * S.shape[1] + S.ix, np.arange(len(ct)))), shape=(npx, len(ct)))
    G = (P @ X[:, genes_idx]).toarray().reshape(S.shape[0], S.shape[1], -1) if sp.issparse(X) else None
    r = np.empty(len(genes_idx), np.float32)
    for s in range(0, len(genes_idx), 256):
        F = gaussian_filter(G[:, :, s:s + 256].astype(np.float32), sigma=(core.SIGMA_PIX, core.SIGMA_PIX, 0), mode="constant")
        F = F[pix] / np.maximum(norm[pix], 1e-9)[:, None]
        F = F - Q @ (Q.T @ F)
        nf = np.linalg.norm(F, axis=0)
        r[s:s + 256] = np.where(nf > 0, (ar @ F) / (np.linalg.norm(ar) * np.maximum(nf, 1e-12)), np.nan)
    return r, int(pix.sum())


if __name__ == "__main__":
    D = load()
    shared = sorted(set(D["C2_CosMx6K"]["var"]) & set(D["C2_Xenium5K"]["var"]) & set(D["C1_CosMx6K"]["var"]))
    rows, det_tab = [], {}
    for mode in ("epi", "all"):
        # detection per dataset (epi: among epithelial cells)
        det = {}
        for ds, d in D.items():
            cells = (d["meta"].ct_major.astype(str) == "Epithelial").to_numpy() if mode == "epi" else np.ones(len(d["meta"]), bool)
            vi = pd.Index(d["var"]).get_indexer(shared)
            ok = vi >= 0
            dd = np.full(len(shared), np.nan)
            dd[ok] = np.asarray((d["X"][cells][:, vi[ok]] > 0).mean(0)).ravel()
            det[ds] = dd
        det = pd.DataFrame(det, index=shared)
        screen = [g for g in shared if all(det.loc[g, ds] >= MIN_DET for ds in DSETS)]
        det_tab[mode] = det.loc[screen]
        print(f"[{mode}] screened genes: {len(screen)} of {len(shared)}", flush=True)
        for ds, d in D.items():
            vi = pd.Index(d["var"]).get_indexer(screen)
            gi = np.flatnonzero(vi >= 0)
            for sec, sub in d["meta"].groupby("section", sort=False):
                res = section_r(d["X"][sub.index.to_numpy()], sub, vi[gi], mode)
                if res is None:
                    print(f"  skip {ds} {sec}", flush=True); continue
                r, npix = res
                rows.append(pd.DataFrame(dict(mode=mode, dataset=ds, section=sec, gene=np.array(screen)[gi], r=r, n_pixels=npix)))
                print(f"  {mode} {ds} {sec}: {npix} px, median r {np.nanmedian(r):.3f}", flush=True)
    R = pd.concat(rows, ignore_index=True)
    R.to_parquet(f"{HERE}/per_section_r.parquet", index=False)
    pd.concat({m: t for m, t in det_tab.items()}, names=["mode", "gene"]).to_csv(f"{HERE}/detection.csv")

"""IFN-gamma field pipeline, copied from IBD_cohort_comp/scripts/_fig_stromal_niche.py
and _fig_mmp9_ifng_specificity.py (field construction, mask, partial correlation,
per-gene effector permutation) with two additions:

  * covariates are handled by residualisation (QR projection) so that local
    cell-type composition fields can be added next to pan-immune density (P8).
    With covariates = [pan-immune] this is numerically the preprint partial r.
  * the 50 permuted IFN-gamma fields are drawn once per section and reused for
    every anchor (MMP9, crypt niche, matched anchors). The preprint scripts drew a
    fresh permutation stream per anchor; the null distribution is the same.

Constants (25 um grid, 75 um Gaussian, density > 0.1, >=200 tissue px, >=500
cells, 50 permutations) are unchanged from the preprint Methods.
"""
from __future__ import annotations
import os, zlib
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

PIX_UM = 25.0
SIGMA_PIX = 75.0 / PIX_UM
MIN_CELL_DENSITY = 0.1
N_PERM = int(os.environ.get("B_NPERM", 50))  # preprint: 50

PAN = ["CD3E", "CD4", "CD8A", "CD68", "CD163", "CD19"]
GENESETS = {
    "full": dict(
        IFNG=["STAT1", "STAT2", "GBP1", "GBP5", "CXCL9", "CXCL10", "CXCL11", "IRF1",
              "IRF7", "IRF8", "OAS1", "MX1", "TAP1", "TAP2", "IDO1", "IFNG"],
        CRYPT=["BMP2", "BMP4", "GREM1", "RSPO3"],
        MYE=["CD68", "CD163", "ITGAX", "ITGAM", "TREM2", "FCGR3A"],
        STROM=["PDGFRA", "PDGFRB", "ENG", "WNT5A", "SFRP1"]),
}
# genes present in BOTH CosMx 1K panels (SAHA healthy, Dulai 1K) and the 6K/5K sets
GENESETS["shared1k"] = {k: [g for g in v if g not in
                            {"STAT2", "GBP1", "GBP5", "CXCL11", "IRF1", "IRF7", "IRF8",
                             "GREM1", "TREM2", "FCGR3A", "SFRP1"}]
                        for k, v in GENESETS["full"].items()}
CT_COVARS = ["Epithelial", "Mesenchymal", "Endothelial", "Myeloid", "T/NK", "B", "Plasma"]


def make_grid(xy, pad=2):
    xmin, ymin = xy.min(0) - pad * PIX_UM
    xmax, ymax = xy.max(0) + pad * PIX_UM
    return xmin, ymin, int(np.ceil((xmax - xmin) / PIX_UM)), int(np.ceil((ymax - ymin) / PIX_UM))


def raster(ix, iy, w, shape):
    g = np.zeros(shape)
    np.add.at(g, (iy, ix), w)
    return g


def smooth(g):
    return gaussian_filter(g, sigma=SIGMA_PIX, mode="constant", cval=0.0)


def basis(cov_cols):
    """Orthonormal basis of [1, covariates] (rank-revealing via SVD)."""
    Z = np.column_stack([np.ones(len(cov_cols[0]))] + list(cov_cols))
    Z = Z / np.maximum(np.linalg.norm(Z, axis=0), 1e-12)
    U, s, _ = np.linalg.svd(Z, full_matrices=False)
    return U[:, s > s[0] * 1e-8]


def resid(v, Q):
    return v - Q @ (Q.T @ v)


def corr_res(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return np.nan
    return float(a @ b / (na * nb))


class Section:
    """Rasterised fields for one section."""

    def __init__(self, sub: pd.DataFrame, seed_key: str):
        xy = sub[["x_um", "y_um"]].to_numpy(float)
        self.n_cells = len(xy)
        xmin, ymin, nx, ny = make_grid(xy)
        self.origin, self.shape = (xmin, ymin), (ny, nx)
        self.ix = np.clip(((xy[:, 0] - xmin) / PIX_UM).astype(int), 0, nx - 1)
        self.iy = np.clip(((xy[:, 1] - ymin) / PIX_UM).astype(int), 0, ny - 1)
        self.sub = sub
        self.density = smooth(raster(self.ix, self.iy, np.ones(len(xy)), self.shape))
        self.mask = self.density > MIN_CELL_DENSITY
        self.rng = np.random.default_rng(zlib.crc32(seed_key.encode()))

    def field(self, genes):
        g = np.zeros(self.shape)
        for gene in genes:
            if gene in self.sub.columns:
                g += raster(self.ix, self.iy, self.sub[gene].to_numpy(float), self.shape)
        return smooth(g)

    def perm_fields(self, genes, n=N_PERM):
        out = []
        cols = [self.sub[g].to_numpy(float) for g in genes if g in self.sub.columns]
        for _ in range(n):
            g = np.zeros(self.shape)
            for w in cols:
                g += raster(self.ix, self.iy, self.rng.permutation(w), self.shape)
            out.append(smooth(g)[self.mask])
        return out

    def ct_fields(self, classes=CT_COVARS):
        ct = self.sub["ct_major"].astype(str).to_numpy()
        return [smooth(raster(self.ix, self.iy, (ct == c).astype(float), self.shape))[self.mask]
                for c in classes if (ct == c).sum() > 0]


def section_axes(sub, gs, seed_key, composition=None, matched=True):
    """composition: None or list of ct_major classes whose smoothed densities are covariates."""
    """Return list of dict rows: one per anchor (MMP9, CRYPT, matched anchors)."""
    S = Section(sub, seed_key)
    if S.n_cells < 500 or S.mask.sum() < 200:
        return [], S
    m = S.mask
    pan = S.field(PAN)[m]
    covs = [pan] + (S.ct_fields(composition) if composition else [])
    Q = basis(covs)
    eff = resid(S.field(gs["IFNG"])[m], Q)
    perms = [resid(p, Q) for p in S.perm_fields(gs["IFNG"])]
    anchors = {"MMP9": (["MMP9"], "axis_MMP9"), "CRYPT": (gs["CRYPT"], "axis_CRYPT")}
    if matched:
        anchors.update({g: ([g], "matched_MYE") for g in gs["MYE"]})
        anchors.update({g: ([g], "matched_STROM") for g in gs["STROM"]})
    rows = []
    for name, (genes, kind) in anchors.items():
        if not any(g in sub.columns for g in genes):
            continue
        a = resid(S.field(genes)[m], Q)
        r = corr_res(a, eff)
        if np.isnan(r):
            continue
        null = np.array([corr_res(a, p) for p in perms])
        null = null[~np.isnan(null)]
        if null.size < 5:
            continue
        mu, sd = null.mean(), null.std()
        rows.append(dict(anchor=name, kind=kind, partial_r_real=r, null_mu=mu, null_sd=sd,
                         z_partial=(r - mu) / sd if sd > 0 else np.nan,
                         n_pixels=int(m.sum()), n_cells=S.n_cells))
    return rows, S


def stouffer(z):
    z = np.asarray([v for v in z if np.isfinite(v)], float)
    return float(z.sum() / np.sqrt(z.size)) if z.size else np.nan


def boot_ci(z, B=5000, seed=0):
    z = np.asarray([v for v in z if np.isfinite(v)], float)
    if z.size < 2:
        return (np.nan, np.nan)
    idx = np.random.default_rng(seed).integers(0, z.size, (B, z.size))
    b = z[idx].sum(1) / np.sqrt(z.size)
    return float(np.quantile(b, .025)), float(np.quantile(b, .975))


if __name__ == "__main__":
    # self-check: residualised r with covariates=[pan] equals the preprint partial-r formula
    rng = np.random.default_rng(1)
    a, b, c = rng.normal(size=(3, 1000))
    b += 0.5 * a + 0.3 * c
    Q = basis([c])
    r_res = corr_res(resid(a, Q), resid(b, Q))
    rab, rac, rbc = np.corrcoef(a, b)[0, 1], np.corrcoef(a, c)[0, 1], np.corrcoef(b, c)[0, 1]
    r_formula = (rab - rac * rbc) / np.sqrt((1 - rac**2) * (1 - rbc**2))
    assert abs(r_res - r_formula) < 1e-10, (r_res, r_formula)
    assert abs(stouffer([1, 2, np.nan]) - 3 / np.sqrt(2)) < 1e-12
    print("ifng_core self-check OK", r_res, r_formula)

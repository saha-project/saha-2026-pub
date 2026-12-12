"""Per-FOV CONCH morphotype <-> CosMx RNA lineage analysis (v2 Fig 3 / preprint Fig 2e).
Inputs: <mapped>/<slide>.{tiles,cells}.parquet from 01_map_tiles_cayuga.py (tiles already in CosMx um),
        fig2e_published_heatmap_values.csv from 02_extract_svg.py.
Usage: 03_fov_analysis.py MAPPED_DIR OUT_DIR
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr, rankdata
from scipy.spatial import cKDTree
from statsmodels.stats.multitest import multipletests
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

MAP, OUT = Path(sys.argv[1]), Path(sys.argv[2])
rng = np.random.default_rng(0)
PRIMARY = ["SAHA_HE_APE_A9_SJ01", "SAHA_HE_APE_A9_TAP03", "SAHA_HE_ILE_A1_SJ01", "SAHA_HE_ILE_A1_TAP03",
           "SAHA_HE_COL_A1_EC02", "SAHA_HE_COL_A1_SJ01", "SAHA_HE_COL_A1_TAP01"]   # the 7 healthy GI H&E in the CONCH set
SENS = [s if s != "SAHA_HE_COL_A1_EC02" else "SAHA_HECR_COL_A1_EC02" for s in PRIMARY]  # same-section H&E for COL EC02
LIN = ["Stem", "Endothelial", "Myeloid", "Lymphoid-B", "Lymphoid-T", "Lymphoid-DC", "Lymphoid-Other",
       "Mesenchymal-Stromal", "Neuronal-Glial", "Erythroid", "Epithelial", "Lymphoid-Plasma"]   # published row order
CL = [17, 2, 11, 6, 5, 13, 0, 8, 3, 1, 14, 9, 7, 16, 4, 15, 12, 10]                           # published column order
MIN_TILES, MIN_CELLS = 10, 100
pub = pd.read_csv(OUT / "fig2e_published_heatmap_values.csv", index_col=0)
pub.columns = pub.columns.astype(int); pub = pub.loc[LIN, CL]


def fov_tables(slide, flip=False):
    t, c = pd.read_parquet(MAP / f"{slide}.tiles.parquet"), pd.read_parquet(MAP / f"{slide}.cells.parquet")
    if flip:  # negative control: mirror the tiles about the cell-extent centre
        t["x_um"] = c.x_um.min() + c.x_um.max() - t.x_um
    box = c.groupby("fov").agg(x0=("x_um", "min"), x1=("x_um", "max"), y0=("y_um", "min"), y1=("y_um", "max"))
    ctr = np.c_[(box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2]
    _, j = cKDTree(ctr).query(t[["x_um", "y_um"]].values)       # nearest FOV centre, then require inside its box
    b = box.iloc[j]
    inside = (t.x_um.values >= b.x0.values) & (t.x_um.values <= b.x1.values) & \
             (t.y_um.values >= b.y0.values) & (t.y_um.values <= b.y1.values)
    t = t[inside].assign(fov=box.index.values[j][inside])
    d, _ = cKDTree(c[["x_um", "y_um"]].values).query(t[["x_um", "y_um"]].values)
    M = pd.crosstab(t.fov, t.leiden).reindex(columns=range(18), fill_value=0)
    R = pd.crosstab(c.fov, c.lineage).reindex(columns=LIN, fill_value=0)
    keep = M.index[(M.sum(1) >= MIN_TILES)].intersection(R.index[R.sum(1) >= MIN_CELLS])
    M, R = M.loc[keep], R.loc[keep]
    idx = pd.MultiIndex.from_product([[slide], keep], names=["slide", "fov"])
    qc = dict(slide=slide, tiles_in_fovs=len(t), frac_tiles_within_20um_of_cell=float((d < 20).mean()),
              n_fov_total=int(box.shape[0]), n_fov_used=len(keep))
    return (M.div(M.sum(1), 0).set_axis(idx), R.div(R.sum(1), 0).set_axis(idx),
            M.sum().rename(slide), R.sum().rename(slide), qc, t, c, box)


def load(slides, flip=False):
    parts = [fov_tables(s, flip) for s in slides]
    X = pd.concat([p[0] for p in parts]); Y = pd.concat([p[1] for p in parts])
    return X, Y, parts


def spearman_grid(X, Y, within_slide=False):
    if within_slide:  # rank within slide, then centre per slide: removes organ/slide-level composition
        X = X.groupby(level=0).rank().groupby(level=0).transform(lambda v: v - v.mean())
        Y = Y.groupby(level=0).rank().groupby(level=0).transform(lambda v: v - v.mean())
    rho = pd.DataFrame(index=LIN, columns=CL, dtype=float); p = rho.copy()
    for l in LIN:
        for k in CL:
            x, y = X[k].values, Y[l].values
            if np.ptp(x) == 0 or np.ptp(y) == 0:
                rho.loc[l, k], p.loc[l, k] = np.nan, np.nan; continue
            r, pv = (pearsonr(x, y) if within_slide else spearmanr(x, y))
            rho.loc[l, k], p.loc[l, k] = r, pv
    q = p.copy(); ok = p.notna().values
    q.values[ok] = multipletests(p.values[ok], method="fdr_bh")[1]
    return rho, p, q


def clr(P, eps=1e-3):
    L = np.log(P + eps); return L - L.mean(1, keepdims=True)


def cca(X, Y, reg=1e-2):
    """Canonical correlations + weights via whitened SVD; ridge `reg` (CLR covariances are singular)."""
    X = X - X.mean(0); Y = Y - Y.mean(0); n = len(X)
    Sxx = X.T @ X / n; Syy = Y.T @ Y / n; Sxy = X.T @ Y / n
    Sxx += reg * np.trace(Sxx) / len(Sxx) * np.eye(len(Sxx)); Syy += reg * np.trace(Syy) / len(Syy) * np.eye(len(Syy))
    ix = np.linalg.inv(np.linalg.cholesky(Sxx)).T; iy = np.linalg.inv(np.linalg.cholesky(Syy)).T
    U, s, Vt = np.linalg.svd(ix.T @ Sxy @ iy)
    return s, ix @ U, iy @ Vt.T


def cv_cca(X, Y, groups, k=3):
    """Leave-one-slide-out: fit weights on the other slides, correlate projections on the held-out slide."""
    out = []
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        _, A, B = cca(X[tr], Y[tr])
        mx, my = X[tr].mean(0), Y[tr].mean(0)
        u, v = (X[te] - mx) @ A[:, :k], (Y[te] - my) @ B[:, :k]
        out.append([pearsonr(u[:, i], v[:, i])[0] for i in range(k)])
    return np.array(out)


def perm_within_slide(Y, groups):
    Yp = Y.copy()
    for g in np.unique(groups):
        ii = np.where(groups == g)[0]; Yp[ii] = Y[rng.permutation(ii)]
    return Yp


def run(slides, tag, nperm=1000):
    X, Y, parts = load(slides)
    groups = X.index.get_level_values(0).values
    res = {"tag": tag, "slides": slides, "n_fov": len(X), "n_fov_per_slide": X.groupby(level=0).size().to_dict()}
    # (b) Spearman per morphotype x lineage
    rho, p, q = spearman_grid(X, Y)
    rw, pw, qw = spearman_grid(X, Y, within_slide=True)
    # per-slide version (n = number of slides; the likely-original unit)
    Ms = pd.concat([pp[2] for pp in parts], axis=1).T; Rs = pd.concat([pp[3] for pp in parts], axis=1).T
    Ms, Rs = Ms.div(Ms.sum(1), 0), Rs.div(Rs.sum(1), 0)
    Ms.index = pd.MultiIndex.from_arrays([Ms.index, Ms.index]); Rs.index = Ms.index
    rs, ps, qs = spearman_grid(Ms, Rs)
    for name, (r_, p_, q_) in {"perFOV_pooled": (rho, p, q), "perFOV_withinslide": (rw, pw, qw),
                               "perSlide": (rs, ps, qs)}.items():
        long = pd.DataFrame({"rho": r_.stack(), "p": p_.stack(), "q_BH": q_.stack()})
        long.index.names = ["lineage", "morphotype"]
        long.to_csv(OUT / f"spearman_{name}_{tag}.csv")
        a, b = r_.values.ravel(), pub.values.ravel(); ok = ~np.isnan(a)
        res[f"{name}_vs_published_pearson"] = float(pearsonr(a[ok], b[ok])[0])
        res[f"{name}_vs_published_sign_agree"] = float((np.sign(a[ok]) == np.sign(b[ok])).mean())
        res[f"{name}_n_q<0.05"] = int((q_.values < 0.05).sum())
        res[f"{name}_median_best_rho_per_cluster"] = float(np.nanmedian(np.nanmax(r_.values, 0)))
    # (a) CCA on CLR proportions
    Xc, Yc = clr(X.values), clr(Y.values)
    s, _, _ = cca(Xc, Yc)
    cv = cv_cca(Xc, Yc, groups)
    null = np.array([cca(Xc, perm_within_slide(Yc, groups))[0][:3] for _ in range(nperm)])
    # null for held-out CV too (shuffle within slide, then LOSO)
    null_cv = np.array([np.median(cv_cca(Xc, perm_within_slide(Yc, groups), groups), 0) for _ in range(200)])
    res["cca_insample"] = s[:5].round(3).tolist()
    res["cca_perm_p"] = [float((1 + (null[:, i] >= s[i]).sum()) / (1 + nperm)) for i in range(3)]
    res["cca_perm_null_median"] = np.median(null, 0).round(3).tolist()
    res["cca_loso_median"] = np.median(cv, 0).round(3).tolist()
    res["cca_loso_per_slide_cc1"] = dict(zip(np.unique(groups), cv[:, 0].round(3).tolist()))
    res["cca_loso_perm_p"] = [float((1 + (null_cv[:, i] >= np.median(cv, 0)[i]).sum()) / 201) for i in range(3)]
    # in-sample CCA at the per-slide unit (n = 7) to show it is degenerate
    res["cca_perSlide_insample_cc1_3"] = cca(clr(Ms.values), clr(Rs.values))[0][:3].round(3).tolist()
    pd.DataFrame(null, columns=["cc1", "cc2", "cc3"]).to_csv(OUT / f"cca_perm_null_{tag}.csv", index=False)
    pd.DataFrame(cv, index=np.unique(groups), columns=["cc1", "cc2", "cc3"]).to_csv(OUT / f"cca_loso_{tag}.csv")
    X.to_csv(OUT / f"fov_morphotype_props_{tag}.csv"); Y.to_csv(OUT / f"fov_lineage_props_{tag}.csv")
    return res, (rho, rw, rs), parts, s, cv, null


def heat(ax, M, title):
    im = ax.imshow(M.values.astype(float), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(M.shape[1])); ax.set_xticklabels(M.columns, fontsize=6)
    ax.set_yticks(range(M.shape[0])); ax.set_yticklabels(M.index, fontsize=6); ax.set_title(title, fontsize=7)
    return im


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight"); fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    allres = []
    res, (rho, rw, rs), parts, s, cv, null = run(PRIMARY, "primary")
    allres.append(res)
    res2, *_ = run(SENS, "sens_HECR_COL_EC02", nperm=300)
    allres.append(res2)
    # mapping QC: true mapping vs mirrored tiles (negative control)
    qc = pd.DataFrame([p[4] for p in parts])
    qc["frac_within_20um_MIRRORED"] = [fov_tables(s_, flip=True)[4]["frac_tiles_within_20um_of_cell"] for s_ in qc.slide]
    aff = json.load(open(OUT / "slide_affines.json"))
    qc["store"] = [aff[s_]["store"].split("/")[1] for s_ in qc.slide]; qc["he_element"] = [aff[s_]["element"] for s_ in qc.slide]
    qc.to_csv(OUT / "mapping_qc.csv", index=False)
    json.dump(allres, open(OUT / "results_summary.json", "w"), indent=1, default=str)
    print(qc.to_string()); print(json.dumps(allres, indent=1, default=str))

    fig, axs = plt.subplots(1, 4, figsize=(17, 3.6))
    heat(axs[0], pub, "Published Fig 2e (read from SVG)")
    heat(axs[1], rs, f"Per slide, Spearman (n = {len(PRIMARY)} slides)")
    heat(axs[2], rho, f"Per FOV pooled, Spearman (n = {res['n_fov']})")
    im = heat(axs[3], rw, "Per FOV within-slide (rank, slide-centred)")
    fig.colorbar(im, ax=axs, shrink=0.8, label="correlation")
    save(fig, "fig_heatmaps_published_vs_recomputed")

    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    for i in range(3):
        axs[0].hist(null[:, i], bins=40, alpha=0.5, label=f"null CC{i+1}")
        axs[0].axvline(s[i], color=f"C{i}", lw=2)
    axs[0].set_xlabel("in-sample canonical correlation"); axs[0].legend(fontsize=6)
    axs[0].set_title("In-sample CCA vs within-slide FOV-shuffle null", fontsize=8)
    axs[1].boxplot([cv[:, i] for i in range(3)], labels=["CC1", "CC2", "CC3"])
    axs[1].set_ylabel("held-out-slide canonical correlation"); axs[1].axhline(0, color="grey", lw=0.5)
    axs[1].set_title("Leave-one-slide-out CCA", fontsize=8)
    save(fig, "fig_cca_perm_cv")

    fig, axs = plt.subplots(2, 4, figsize=(16, 8))
    for ax, p in zip(axs.ravel(), parts):
        t, c, box = p[5], p[6], p[7]
        cc = c.sample(min(len(c), 40000), random_state=0)
        ax.scatter(cc.x_um, cc.y_um, s=0.1, c="lightgrey", rasterized=True)
        ax.scatter(t.x_um, t.y_um, s=1.5, c=t.leiden, cmap="tab20", vmin=0, vmax=19, rasterized=True)
        for _, b in box.iterrows():
            ax.add_patch(plt.Rectangle((b.x0, b.y0), b.x1 - b.x0, b.y1 - b.y0, fill=False, lw=0.3, ec="k"))
        ax.set_title(f"{p[4]['slide']}  ({p[4]['n_fov_used']} FOVs)", fontsize=7); ax.set_aspect("equal"); ax.invert_yaxis()
    axs.ravel()[-1].axis("off")
    save(fig, "fig_mapping_qc_tiles_on_fovs")

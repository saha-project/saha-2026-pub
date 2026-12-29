"""Serial-section protein check (64-plex CP section vs CR RNA section of the same block/run).

Protein labels are not used (SCIMAP gating is unreliable in these organs, H_maxfuse diagnosis); instead raw marker
intensity per tile is correlated with the RNA lineage fraction per tile, for the new labels and the release labels.
Registration: rigid dihedral + translation by FFT cross-correlation of cell-density masks (same recipe as
H_maxfuse/scripts/02_metrics.py register()). Output outputs/protein_tile_rho.csv.
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from annot_lib import P, read_table

PAIRS = [("saha-v1-lymph-node", "LN_A1_EC03"), ("saha-v1-pancreas-cosmx", "PANC_A1_EC02"), ("saha-v1-pancreas-cosmx", "PANC_A1_SJ01"),
         ("saha-v1-liver", "LIV_A1_TAP01"), ("saha-v1-liver", "LIV_A2_TAP01"),
         ("saha-v1-bone-marrow", "BM_I17_TAP03"), ("saha-v1-bone-marrow", "BM_I18_TAP03")]
TESTS = [("T/NK", "CD3"), ("T/NK", "CD8"), ("B", "CD20"), ("B", "CD19"), ("Plasma", "CD138"), ("Myeloid", "CD68"),
         ("Myeloid", "CD163"), ("Endothelial", "CD31"), ("Stromal", "SMA"), ("EPI", "EpCAM"), ("EPI", "Channel-PanCK"),
         ("Granulocyte", "CD15"), ("HSPC", "CD34"), ("IMMUNE", "CD45")]
GROUP = {"EPI": {"Epithelial", "Hepatocyte", "Endocrine"}, "IMMUNE": {"T/NK", "B", "Plasma", "Myeloid", "Mast", "Granulocyte"}}
TILE, MINC = 2000, 30   # 2000 px ~ 240 um


# --- copied from H_maxfuse/scripts/02_metrics.py (unchanged) ---
def density(x, y, x0, y0, nb, b):
    i = np.clip(((x - x0) / b).astype(int), 0, nb - 1)
    j = np.clip(((y - y0) / b).astype(int), 0, nb - 1)
    im = np.zeros((nb, nb))
    np.add.at(im, (i, j), 1)
    return (im > 0).astype(float)


def dihedral(x, y, k):
    if k >= 4:
        x = -x
    for _ in range(k % 4):
        x, y = -y, x
    return x, y


def register(rx, ry, px, py, b=300):
    best = None
    span = max(np.ptp(rx), np.ptp(ry), np.ptp(px), np.ptp(py))
    nb = int(2 ** np.ceil(np.log2(2 * span / b + 4)))
    R = density(rx - rx.min(), ry - ry.min(), 0, 0, nb, b)
    FR = np.fft.fft2(R)
    for k in range(8):
        qx, qy = dihedral(px, py, k)
        Q = density(qx - qx.min(), qy - qy.min(), 0, 0, nb, b)
        cc = np.real(np.fft.ifft2(FR * np.conj(np.fft.fft2(Q))))
        s = cc.max() / np.sqrt(R.sum() * Q.sum())
        i, j = np.unravel_index(cc.argmax(), cc.shape)
        i = i - nb if i > nb // 2 else i
        j = j - nb if j > nb // 2 else j
        if best is None or s > best[0]:
            best = (s, k, rx.min() - qx.min() + i * b, ry.min() - qy.min() + j * b)
    s, k, tx, ty = best
    qx, qy = dihedral(px, py, k)
    return qx + tx, qy + ty, s, k
# ---


rows = []
for rec, key in PAIRS:
    cells = pd.read_parquet(f"{P}/outputs/cells_SAHA_CR_{key}.parquet")
    pobs, pvar, PX, _ = read_table(rec, f"SAHA_CP_{key}")
    qx, qy, score, k = register(cells.x_px.values, cells.y_px.values, pobs.CenterX_global_px.values, pobs.CenterY_global_px.values)
    ptile = pd.Series((qx // TILE).astype(int).astype(str)) + "_" + pd.Series((qy // TILE).astype(int).astype(str))
    q = cells[cells.qc_cell].copy()
    q["tile"] = (q.x_px // TILE).astype(int).astype(str) + "_" + (q.y_px // TILE).astype(int).astype(str)
    pc = ptile.value_counts()
    rc = q.tile.value_counts()
    tiles = sorted(set(pc[pc >= MINC].index) & set(rc[rc >= MINC].index))
    mk = [m for _, m in TESTS if m in set(pvar)]
    M = pd.DataFrame(np.log1p(PX[:, [list(pvar).index(m) for m in mk]].toarray()), columns=mk)
    M["tile"] = ptile.values
    pm = M[M.tile.isin(tiles)].groupby("tile").mean()
    for scheme in ["label_broad_call", "allgenes_broad_call", "marker_label", "release_lineage"]:
        if (q[scheme] == "none").all():
            continue
        lab = q[q.tile.isin(tiles)]
        for lin, m in TESTS:
            if m not in pm:
                continue
            members = GROUP.get(lin, {lin})
            fr = lab.assign(v=lab[scheme].isin(members)).groupby("tile").v.mean().reindex(pm.index)
            r, pv = spearmanr(fr, pm[m]) if fr.std() > 0 else (np.nan, np.nan)
            rows.append(dict(pair=key, reg_score=round(score, 3), n_tiles=len(tiles), scheme=scheme, lineage=lin, marker=m,
                             mean_frac=float(fr.mean()), rho=r, p=pv))
    print(key, "reg", round(score, 3), "tiles", len(tiles), flush=True)
pd.DataFrame(rows).to_csv(f"{P}/outputs/protein_tile_rho.csv", index=False)
print(pd.DataFrame(rows).pivot_table(index=["pair", "lineage", "marker"], columns="scheme", values="rho").round(2).to_string())

"""Breadth-tier RNA-protein agreement, per organ (all inputs from 01_extract_cayuga.py).

M1  MaxFuse-matched label agreement: SCIMAP protein lineage vs `celltype_mf`
    (InSituType_Broad of the MaxFuse-matched RNA cell). MaxFuse was run with
    labels1=labels2=None and shared features = protein/gene pairs only
    (saha-maxfuse/MaxFuse.py), so the labels did not drive the matching.
M2  Label-free spatial composition: serial CP/CR sections registered rigidly by
    cell-density cross-correlation (8 dihedral orientations x FFT translation);
    lineage proportions per 0.5 mm tile, RNA vs protein; null = tiles paired at random.
M3  Pseudobulk RNA-protein rho: per marker, Spearman across harmonized lineages
    (each modality's own labels; no cell pairing), median over markers; plus the
    label-free "mean RNA vs mean protein across markers" per organ.
"""
import numpy as np, pandas as pd, sys
from scipy.stats import spearmanr, pearsonr
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import accuracy_score, balanced_accuracy_score, adjusted_rand_score, cohen_kappa_score

D = sys.argv[1]           # folder with the Cayuga outputs
O = sys.argv[2]           # output folder
CONV = sys.argv[3]
rng = np.random.default_rng(0)

PRT_MAP = {"Epithelial": "Epithelial", "Endothelial": "Endothelial", "Stroma": "Stromal",
           "T Cells": "T", "B Cells": "B", "Myeloid": "Myeloid", "Dendritic Cells": "Myeloid",
           "Immune": "Immune-other"}
RNA_MAP = {"Epithelial": "Epithelial", "Stem": "Epithelial", "Endothelial": "Endothelial",
           "Mesenchymal-Stromal": "Stromal", "Neuronal-Glial": "Stromal", "Lymphoid-T": "T",
           "Lymphoid-B": "B", "Myeloid": "Myeloid", "Lymphoid-DC": "Myeloid",
           "Lymphoid-Other": "Immune-other", "Immune-Other": "Immune-other", "Lymphoid-Plasma": "Immune-other"}
# Erythroid / None / Unknown -> dropped
COARSE = {"Epithelial": "Epithelial", "Endothelial": "Endothelial", "Stromal": "Stromal",
          "T": "Immune", "B": "Immune", "Myeloid": "Immune", "Immune-other": "Immune"}
LIN = ["Epithelial", "Endothelial", "Stromal", "T", "B", "Myeloid", "Immune-other"]

p = pd.read_parquet(f"{D}/prt_cells.parquet")
p["phen"] = p["phenotype"].str.replace("likely-", "", regex=False)
p["lin_p"] = p["phen"].map(PRT_MAP)
p["lin_mf"] = p["celltype_mf"].map(RNA_MAP)
r = pd.read_parquet(f"{D}/rna_cells.parquet")
r["lin"] = r["Insitutype_Broad"].map(RNA_MAP)
r["organ"] = r["SAHA_organcode"].astype(str)

# ---------------- M1 ----------------
rows, conf = [], []
for org, g in p.groupby("organ"):
    n_all = len(g)
    g = g.dropna(subset=["lin_p", "lin_mf"])
    for level, f in [("7-lineage", lambda s: s), ("4-compartment", lambda s: s.map(COARSE))]:
        a, b = f(g["lin_p"]), f(g["lin_mf"])
        pa, pb = a.value_counts(normalize=True), b.value_counts(normalize=True)
        chance = float((pa * pb.reindex(pa.index).fillna(0)).sum())
        bperm = rng.permutation(b.values)
        rows.append(dict(organ=org, level=level, n_protein_cells=n_all, n_scored=len(g),
                         frac_matched=len(g) / n_all,
                         accuracy=accuracy_score(a, b), chance_accuracy=chance,
                         balanced_accuracy=balanced_accuracy_score(a, b),
                         balanced_accuracy_perm=balanced_accuracy_score(a, bperm),
                         kappa=cohen_kappa_score(a, b), ARI=adjusted_rand_score(a, b),
                         ARI_perm=adjusted_rand_score(a, bperm)))
    ct = pd.crosstab(g["lin_p"], g["lin_mf"])
    ct.insert(0, "organ", org)
    conf.append(ct)
    # per-lineage recall (SCIMAP as reference)
m1 = pd.DataFrame(rows)
m1.to_csv(f"{O}/M1_maxfuse_label_agreement.csv", index=False)
pd.concat(conf).to_csv(f"{O}/M1_confusion_scimap_rows_vs_maxfuse_cols.csv")
rec = []
for org, g in p.dropna(subset=["lin_p", "lin_mf"]).groupby("organ"):
    for l, h in g.groupby("lin_p"):
        rec.append(dict(organ=org, scimap_lineage=l, n=len(h), recall=(h["lin_mf"] == l).mean(),
                        rna_frac_of_lineage=(g["lin_mf"] == l).mean()))
pd.DataFrame(rec).to_csv(f"{O}/M1_per_lineage_recall.csv", index=False)
print(m1.round(3).to_string())


# ---------------- M2 ----------------
def density(x, y, x0, y0, nb, b):
    i = np.clip(((x - x0) / b).astype(int), 0, nb - 1)
    j = np.clip(((y - y0) / b).astype(int), 0, nb - 1)
    im = np.zeros((nb, nb))
    np.add.at(im, (i, j), 1)
    return (im > 0).astype(float)


def dihedral(x, y, k):
    # 8 orientations: rotate by 90*k%4, flip if k>=4
    if k >= 4:
        x = -x
    for _ in range(k % 4):
        x, y = -y, x
    return x, y


def register(rx, ry, px, py, b=300):
    """Rigid (dihedral + translation) alignment of protein coords onto RNA coords."""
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


def props(df, key):
    t = pd.crosstab(df[key], df["lin"]).reindex(columns=LIN, fill_value=0)
    return t


TILE, MINC = 4000, 100     # 4000 px ~ 0.48 mm at 0.12 um/px; >=100 typed cells per modality
reg_rows, tile_rows, sec_rows = [], [], []
p["key"] = p["SAHA_name"].str.replace("SAHA_CP_", "", regex=False)
r["key"] = r["SAHA_name"].str.replace("SAHA_CR_", "", regex=False)
for key in sorted(set(p["key"]) & set(r["key"])):
    pp = p[(p["key"] == key)].dropna(subset=["lin_p"]).copy()
    rr = r[(r["key"] == key)].dropna(subset=["lin"]).copy()
    org = pp["organ"].iloc[0]
    pp["lin"] = pp["lin_p"]
    # section-level composition (no registration needed)
    a = props(pp.assign(s=key), "s").iloc[0]; b = props(rr.assign(s=key), "s").iloc[0]
    a, b = a / a.sum(), b / b.sum()
    sec_rows.append(dict(organ=org, sample=key, n_prt=len(pp), n_rna=len(rr),
                         pearson=pearsonr(a, b)[0], JSD=jensenshannon(a, b, base=2),
                         **{f"prt_{l}": a[l] for l in LIN}, **{f"rna_{l}": b[l] for l in LIN}))
    qx, qy, score, k = register(rr["CenterX_global_px"].values, rr["CenterY_global_px"].values,
                                pp["CenterX_global_px"].values, pp["CenterY_global_px"].values)
    pp["X"], pp["Y"] = qx, qy
    rr["X"], rr["Y"] = rr["CenterX_global_px"].values, rr["CenterY_global_px"].values
    for d in (pp, rr):
        d["tile"] = (d["X"] // TILE).astype(int).astype(str) + "_" + (d["Y"] // TILE).astype(int).astype(str)
    A, B = props(pp, "tile"), props(rr, "tile")
    common = [t for t in A.index.intersection(B.index) if A.loc[t].sum() >= MINC and B.loc[t].sum() >= MINC]
    reg_rows.append(dict(organ=org, sample=key, overlap_score=score, orientation=k, n_tiles=len(common)))
    if len(common) < 3:
        continue
    A = A.loc[common].div(A.loc[common].sum(1), axis=0)
    B = B.loc[common].div(B.loc[common].sum(1), axis=0)
    perm = rng.permutation(len(common))
    for i, t in enumerate(common):
        a, b, bn = A.loc[t].values, B.loc[t].values, B.iloc[perm[i]].values
        tile_rows.append(dict(organ=org, sample=key, tile=t, n_prt=int(pp["tile"].eq(t).sum()),
                              n_rna=int(rr["tile"].eq(t).sum()),
                              pearson=pearsonr(a, b)[0] if a.std() > 0 and b.std() > 0 else np.nan,
                              JSD=jensenshannon(a, b, base=2),
                              pearson_null=pearsonr(a, bn)[0] if a.std() > 0 and bn.std() > 0 else np.nan,
                              JSD_null=jensenshannon(a, bn, base=2),
                              **{f"prt_{l}": A.loc[t, l] for l in LIN}, **{f"rna_{l}": B.loc[t, l] for l in LIN}))
    # per-lineage across-tile correlation (does the tile-to-tile variation agree?)
    for l in LIN:
        if A[l].std() > 0 and B[l].std() > 0:
            tile_rows.append(dict(organ=org, sample=key, tile=f"__lineage_{l}",
                                  pearson=spearmanr(A[l], B[l])[0], n_prt=len(common)))
pd.DataFrame(reg_rows).to_csv(f"{O}/M2_registration.csv", index=False)
sec = pd.DataFrame(sec_rows); sec.to_csv(f"{O}/M2_section_composition.csv", index=False)
tiles = pd.DataFrame(tile_rows); tiles.to_csv(f"{O}/M2_tile_composition.csv", index=False)
tt = tiles[~tiles["tile"].str.startswith("__")]
ll = tiles[tiles["tile"].str.startswith("__")]
m2 = tt.groupby("organ").agg(n_sections=("sample", "nunique"), n_tiles=("tile", "size"),
                             median_r=("pearson", "median"), median_r_null=("pearson_null", "median"),
                             median_JSD=("JSD", "median"), median_JSD_null=("JSD_null", "median"))
m2["median_lineage_across_tile_rho"] = ll.groupby("organ")["pearson"].median()
m2 = m2.join(sec.groupby("organ").agg(section_r=("pearson", "median"), section_JSD=("JSD", "median")))
m2.to_csv(f"{O}/M2_summary_per_organ.csv")
print(pd.DataFrame(reg_rows).round(3).to_string()); print(m2.round(3).to_string())

# ---------------- M3 ----------------
conv = pd.read_csv(CONV)
pairs = [(pr, g) for pr, gs in conv.values if "Ignore" not in gs for g in gs.split("/")]
pbp = pd.read_csv(f"{D}/prt_pseudobulk.csv")
pbr = pd.read_csv(f"{D}/rna_pseudobulk.csv")
pbr = pbr[pbr["stat"] == "mean"]
pbp["lin"] = pbp["phenotype"].map(PRT_MAP); pbr["lin"] = pbr["Insitutype_Broad"].map(RNA_MAP)
pbr["organ"] = pbr["SAHA_name"].map(r.drop_duplicates("SAHA_name").set_index("SAHA_name")["organ"])
pairs = [(pr, g) for pr, g in pairs if pr in pbp.columns and g in pbr.columns]


def wmean(df, cols):
    df = df.dropna(subset=["lin"])
    return df.groupby(["organ", "lin"]).apply(lambda h: pd.Series(np.average(h[cols], axis=0, weights=h["n"]), cols))


P = wmean(pbp, sorted({a for a, _ in pairs})); R = wmean(pbr, sorted({b for _, b in pairs}))
m3rows, mk = [], []
for org in sorted(set(P.index.get_level_values(0)) & set(R.index.get_level_values(0))):
    lins = P.loc[org].index.intersection(R.loc[org].index)
    rhos = []
    for pr, g in pairs:
        x, y = R.loc[org].loc[lins, g], P.loc[org].loc[lins, pr]
        rho = spearmanr(x, y)[0] if x.std() > 0 and y.std() > 0 else np.nan
        rhos.append(rho); mk.append(dict(organ=org, protein=pr, gene=g, n_lineages=len(lins), rho=rho))
    # label-free: mean over all cells of organ, across markers
    pa = (pbp[pbp.organ == org].set_index("phenotype")); ra = pbr[pbr.organ == org]
    allp = np.average(pbp.loc[pbp.organ == org, [a for a, _ in pairs]], axis=0, weights=pbp.loc[pbp.organ == org, "n"])
    allr = np.average(ra[[b for _, b in pairs]], axis=0, weights=ra["n"])
    m3rows.append(dict(organ=org, n_lineages=len(lins), n_pairs=len(pairs),
                       median_per_marker_rho_across_lineages=np.nanmedian(rhos),
                       frac_markers_rho_pos=np.nanmean(np.array(rhos) > 0),
                       across_marker_rho_bulk=spearmanr(allr, allp)[0]))
pd.DataFrame(mk).to_csv(f"{O}/M3_per_marker_rho.csv", index=False)
m3 = pd.DataFrame(m3rows); m3.to_csv(f"{O}/M3_summary_per_organ.csv", index=False)
print(m3.round(3).to_string())
mkd = pd.DataFrame(mk)
print("pooled median per-marker rho", mkd["rho"].median(), "markers x organs", len(mkd))

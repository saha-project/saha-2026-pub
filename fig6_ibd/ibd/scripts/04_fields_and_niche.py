"""P7 (IFN-gamma field regions) + P9 (crypt-niche program by cell type; loss vs
displacement).

Field definition (new; the preprint Methods define the inference grid and tissue
mask but no field-region threshold):
  * same 25 um grid / 75 um Gaussian / density > 0.1 tissue mask as the Z pipeline;
  * IFN score s(x) = smoothed IFN-composite / smoothed cell density
    (= local mean per-cell IFN-composite, so it does not just track cellularity);
  * a pixel is "field" if s > the 95th percentile of s over all in-tissue pixels of
    the panel-matched healthy reference (CosMx 6K and C1: C2 healthy I0400 CosMx 6K;
    Xenium 5K: I0400 Xenium 5K; CosMx 1K: SAHA healthy ileum, 12 sections). The
    reference therefore has ~5% field area by construction. Sensitivity: 90th, 99th.
  * fields = 8-connected components >= 4 px (2,500 um^2).
Outputs: tables/fields_per_field.csv, fields_per_section.csv, crypt_by_celltype.csv,
stromal_density_distance.csv, cache/cell_field_labels.parquet
"""
import os, sys
import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ifng_core as core

B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIX_AREA = core.PIX_UM ** 2
MIN_PX = 4
RUNS = {  # dataset -> (gene set, reference dataset, reference sections or None=all)
    "C2_CosMx6K": ("full", "C2_CosMx6K", ["cosmx_c1_1"]),
    "C2_Xenium5K": ("full", "C2_Xenium5K", ["xenium_c1_1"]),
    "C1_CosMx6K": ("full", "C2_CosMx6K", ["cosmx_c1_1"]),
    "C2_CosMx1K": ("shared1k", "SAHA_H_CosMx1K", None),
    "SAHA_H_CosMx1K": ("shared1k", "SAHA_H_CosMx1K", None),
}
STROMA = {"Mesenchymal", "Endothelial", "Neuron"}

data = {ds: pd.read_parquet(f"{B}/cache/{ds}.parquet") for ds in RUNS}


def score_maps(ds, gs):
    out = {}
    for sec, sub in data[ds].groupby("section", sort=False):
        S = core.Section(sub, sec)
        if S.n_cells < 500 or S.mask.sum() < 200:
            continue
        ifn = S.field(core.GENESETS[gs]["IFNG"])
        s = np.where(S.mask, ifn / np.maximum(S.density, 1e-9), np.nan)
        out[sec] = (S, s)
    return out


maps = {ds: score_maps(ds, gs) for ds, (gs, _, _) in RUNS.items()}
thr = {}
for ds, (gs, ref, refsec) in RUNS.items():
    pool = np.concatenate([s[S.mask] for sec, (S, s) in maps[ref].items()
                           if refsec is None or sec in refsec])
    thr[ds] = {q: float(np.quantile(pool, q)) for q in (0.90, 0.95, 0.99)}
print("thresholds:", {k: {q: round(v, 3) for q, v in d.items()} for k, d in thr.items()})

field_rows, sec_rows, cell_lab = [], [], []
for ds, secmaps in maps.items():
    for sec, (S, s) in secmaps.items():
        sub = S.sub
        meta = dict(dataset=ds, section=sec, patient=sub.patient.iloc[0], state=sub.state.iloc[0],
                    tissue=sub.tissue.iloc[0], platform=sub.platform.iloc[0], panel=sub.panel.iloc[0])
        tissue_mm2 = S.mask.sum() * PIX_AREA / 1e6
        for q, t in thr[ds].items():
            fm = S.mask & (s > t)
            lab, n = ndimage.label(fm, structure=np.ones((3, 3)))
            sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
            keep = np.where(sizes >= MIN_PX)[0] + 1
            fm = np.isin(lab, keep)
            for k in keep:
                px = lab == k
                field_rows.append(dict(meta, q=q, field_id=int(k), area_um2=float(px.sum() * PIX_AREA),
                                       mean_score=float(np.nanmean(s[px]))))
            sec_rows.append(dict(meta, q=q, threshold=t, tissue_mm2=tissue_mm2, n_fields=len(keep),
                                 fields_per_mm2=len(keep) / tissue_mm2,
                                 frac_tissue_in_field=fm.sum() / S.mask.sum(),
                                 n_cells=S.n_cells))
            if q == 0.95:
                # distance (um) from each pixel to nearest field pixel; 0 inside
                dist = ndimage.distance_transform_edt(~fm) * core.PIX_UM if fm.any() else np.full(fm.shape, np.nan)
                cell_lab.append(pd.DataFrame(dict(
                    cell=sub.cell.values, dataset=ds, section=sec, in_tissue=S.mask[S.iy, S.ix],
                    in_field=fm[S.iy, S.ix], dist_to_field_um=dist[S.iy, S.ix],
                    tissue_mm2=tissue_mm2, field_mm2=fm.sum() * PIX_AREA / 1e6)))

pd.DataFrame(field_rows).to_csv(f"{B}/tables/fields_per_field.csv", index=False)
secdf = pd.DataFrame(sec_rows)
secdf.to_csv(f"{B}/tables/fields_per_section.csv", index=False)
cl = pd.concat(cell_lab)
cl.to_parquet(f"{B}/cache/cell_field_labels.parquet", index=False)

# ---------------- P9: who carries the crypt-niche program --------------------
CRYPT = ["BMP2", "BMP4", "GREM1", "RSPO3"]
ct_rows, dd_rows = [], []
for ds in RUNS:
    d = data[ds].merge(cl[cl.dataset == ds].drop(columns="dataset"), on=["cell", "section"], how="inner")
    d = d[d.in_tissue]
    genes = [g for g in CRYPT if g in d.columns]
    d["crypt_sum"] = d[genes].sum(1)
    d["label"] = np.where(d.ct_major.isin(STROMA), d.ct_minor.astype(str), d.ct_major.astype(str))
    for (state, lab), g in d.groupby(["state", "label"]):
        row = dict(dataset=ds, state=state, label=lab, n_cells=len(g),
                   share_of_crypt_signal=g.crypt_sum.sum() / d[d.state == state].crypt_sum.sum())
        for gene in genes:
            row[f"{gene}_frac_pos"] = float((g[gene] > 0).mean())
            row[f"{gene}_share"] = g[gene].sum() / d.loc[d.state == state, gene].sum()
        ct_rows.append(row)
    # density + distance per stromal subtype per section
    for sec, g in d.groupby("section"):
        tissue = g.tissue_mm2.iloc[0]; fmm2 = g.field_mm2.iloc[0]
        all_in = g.in_field.mean(); all_med = g.dist_to_field_um.median()
        sub_labels = sorted(set(g.label[g.ct_major.isin(STROMA)]))
        groups = {lab: g[g.label == lab] for lab in sub_labels}
        groups["ALL_MESENCHYMAL"] = g[g.ct_major == "Mesenchymal"]
        groups["CRYPT_PROGRAM_POS_MES"] = g[(g.ct_major == "Mesenchymal") & (g.crypt_sum > 0)]
        for lab, h in groups.items():
            if len(h) == 0:
                continue
            dd_rows.append(dict(dataset=ds, section=sec, patient=g.patient.iloc[0], state=g.state.iloc[0],
                                label=lab, n=len(h), density_per_mm2=len(h) / tissue,
                                density_in_field_per_mm2=h.in_field.sum() / fmm2 if fmm2 > 0 else np.nan,
                                density_out_field_per_mm2=(~h.in_field).sum() / (tissue - fmm2),
                                frac_in_field=h.in_field.mean(), frac_all_cells_in_field=all_in,
                                field_enrichment=h.in_field.mean() / all_in if all_in > 0 else np.nan,
                                median_dist_um=h.dist_to_field_um.median(), median_dist_all_cells_um=all_med))
pd.DataFrame(ct_rows).to_csv(f"{B}/tables/crypt_by_celltype.csv", index=False)
pd.DataFrame(dd_rows).to_csv(f"{B}/tables/stromal_density_distance.csv", index=False)

pd.set_option("display.width", 250)
print(secdf[secdf.q == 0.95].groupby(["dataset", "state"])[["n_fields", "fields_per_mm2", "frac_tissue_in_field", "tissue_mm2"]]
      .agg(["median", "min", "max", "count"]).round(3).to_string())

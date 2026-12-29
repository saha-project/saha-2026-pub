#!/usr/bin/env python
"""Analysis 3: same-section RNA-protein on CosMx PROS A2/A3.

RNA (19K) and protein (64-plex) were run on the same slide 6 days apart and segmented
independently, so there is no shared cell id. Cells are paired by mutual nearest
centroid within a tolerance, in the merged store's common frame (protein vectors already
carry the protein->RNA grid translation). This is spatial matching across two independent
segmentations, NOT a same-cell measurement.

Controls:
  * chance match rate: protein centroids shifted by a fixed 25 um offset, re-matched
  * neighbourhood baseline: RNA cell paired with a protein cell 8-20 um away (not itself),
    which measures how much per-cell rho is explained by local tissue context alone
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import json
from pathlib import Path
import anndata as ad, numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

W = Path(f"{SAHA_DATA_DIR}/analysis/E_pros_depth")
EX = f"{SAHA_DATA_DIR}/release_v2/export"
OUT = W / "out" / "a3"
PX = 0.12031
TOLS = [0.5, 1, 1.5, 2, 3, 4, 5, 8]
TOL = 3.0

# protein target -> RNA gene. CD45RA shares PTPRC with CD45 (isoform-level, flagged).
P2G = {"4-1BB": "TNFRSF9", "B7-H3": "CD276", "Bcl-2": "BCL2", "Beta-catenin": "CTNNB1",
       "CCR7": "CCR7", "CD11b": "ITGAM", "CD11c": "ITGAX", "CD123": "IL3RA", "CD127": "IL7R",
       "CD138": "SDC1", "CD14": "CD14", "CD15": "FUT4", "CD16": "FCGR3A", "CD163": "CD163",
       "CD19": "CD19", "CD20": "MS4A1", "CD27": "CD27", "CD3": "CD3E", "CD31": "PECAM1",
       "CD34": "CD34", "CD38": "CD38", "CD39": "ENTPD1", "CD4": "CD4", "CD40": "CD40",
       "CD45": "PTPRC", "CD45RA": "PTPRC", "CD56": "NCAM1", "CD68": "CD68", "CD8": "CD8A",
       "CTLA4": "CTLA4", "EGFR": "EGFR", "EpCAM": "EPCAM", "FABP4": "FABP4", "FOXP3": "FOXP3",
       "Fibronectin": "FN1", "GITR": "TNFRSF18", "GZMA": "GZMA", "GZMB": "GZMB",
       "HLA-DR": "HLA-DRA", "Her2": "ERBB2", "ICAM1": "ICAM1", "ICOS": "ICOS", "IDO1": "IDO1",
       "IL-18": "IL18", "IL-1b": "IL1B", "IgD": "IGHD", "Ki-67": "MKI67", "LAG3": "LAG3",
       "LAMP1": "LAMP1", "NF-kB p65": "RELA", "PD-1": "PDCD1", "PD-L1": "CD274",
       "PD-L2": "PDCD1LG2", "SMA": "ACTA2", "STING": "STING1", "TCF7": "TCF7",
       "Tim-3": "HAVCR2", "VISTA": "VSIR", "Vimentin": "VIM", "iNOS": "NOS2", "p53": "TP53",
       "pan-RAS": "KRAS"}
ALIASES = {"STING1": ["TMEM173"], "VSIR": ["C10orf54"], "ACP3": ["ACPP"]}


def mnn(a, b, tol):
    """Mutual nearest neighbours within tol. Returns (ia, ib, dist, dxy)."""
    da, ia = cKDTree(b).query(a, k=1)
    db, ib = cKDTree(a).query(b, k=1)
    i = np.arange(len(a))
    ok = (ib[ia] == i) & (da <= tol)
    return i[ok], ia[ok], da[ok], b[ia[ok]] - a[i[ok]]


def spearman_cols(R, P):
    return np.array([spearmanr(R[:, j], P[:, j])[0] for j in range(R.shape[1])])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cl = pd.read_parquet(W / "out/a1/cell_labels.parquet").join(pd.read_parquet(W / "out/a1/ref_types.parquet"))
    rate_rows, marker_rows, type_rows, summary = [], [], [], {}
    for s in ["A2", "A3"]:
        r = ad.read_zarr(f"{EX}/SAHA_CosMx_PROS_{s}.zarr/tables/rna")
        p = ad.read_zarr(f"{EX}/SAHA_CosMx_PROS_{s}.zarr/tables/protein")
        r.obs_names = [f"{s}_{i}" for i in r.obs["cell"].astype(str)]
        rxy = r.obsm["global"].astype(float) * PX
        pxy = p.obsm["global"].astype(float) * PX

        # --- match rate vs tolerance, with and without residual offset correction -----
        _, _, _, d5 = mnn(rxy, pxy, 5.0)
        off = np.median(d5, axis=0)  # systematic residual between runs (um)
        summary[s] = dict(n_rna=int(r.n_obs), n_protein=int(p.n_obs),
                          residual_offset_um=off.tolist(), residual_offset_mag_um=float(np.hypot(*off)))
        for corr in [False, True]:
            pp = pxy - off if corr else pxy
            for t in TOLS:
                ia, ib, d, _ = mnn(rxy, pp, t)
                ic, _, _, _ = mnn(rxy, pp + np.array([25.0, 0]), t)  # chance
                rate_rows.append(dict(slide=s, offset_corrected=corr, tol_um=t, n_matched=len(ia),
                                      frac_rna_matched=len(ia) / r.n_obs, frac_prt_matched=len(ia) / p.n_obs,
                                      median_dist_um=float(np.median(d)) if len(d) else np.nan,
                                      chance_frac_rna=len(ic) / r.n_obs))
        pxy = pxy - off  # use the offset-corrected positions downstream
        ia, ib, dist, _ = mnn(rxy, pxy, TOL)
        # size agreement of matched pairs (sanity: same cell -> similar area)
        ra = r.obs["Area.um2"].values[ia]; pa = p.obs["Area.um2"].values[ib]
        summary[s].update(matched_at_3um=int(len(ia)), area_spearman_matched=float(spearmanr(ra, pa)[0]))

        # neighbourhood baseline pairs: for each matched RNA cell, a protein cell 8-20 um away
        tree = cKDTree(pxy)
        rng = np.random.default_rng(0)
        nb = np.full(len(ia), -1)
        cand = tree.query_ball_point(rxy[ia], 20.0)
        for k, cs in enumerate(cand):
            cs = [c for c in cs if np.hypot(*(pxy[c] - rxy[ia[k]])) >= 8.0]
            if cs: nb[k] = rng.choice(cs)
        okn = nb >= 0

        # --- expression ------------------------------------------------------------------
        rg = set(r.var_names)
        pairs = []
        for prot, gene in P2G.items():
            g = gene if gene in rg else next((a for a in ALIASES.get(gene, []) if a in rg), None)
            if prot in p.var_names and g:
                pairs.append((prot, g))
        summary[s]["n_marker_pairs"] = len(pairs)
        summary[s]["unmapped"] = [k for k, v in P2G.items() if (k, v) not in pairs and
                                  not any(pp_[0] == k for pp_ in pairs)]
        genes = [g for _, g in pairs]; prots = [pr for pr, _ in pairs]
        tot = np.asarray(r.X.sum(1)).ravel()
        Rall = r[:, genes].X.toarray() / tot[:, None] * 1000  # counts per 1k
        R = np.log1p(Rall[ia])
        P = np.log1p(np.asarray(p[:, prots].X.todense()))
        Pm = P[ib]; Pn = P[nb[okn]]
        rho_cell = spearman_cols(R, Pm)
        rho_nb = spearman_cols(R[okn], Pn)
        types = cl.reindex(np.asarray(r.obs_names)[ia])["ref_type"].values
        celesta = p.obs[[c for c in p.obs.columns if "final_cell_type" in c][0]].astype(str).values

        for j, (prot, g) in enumerate(pairs):
            # within-type per-cell rho (removes the between-type component)
            wt = []
            for t in pd.unique(types[pd.notna(types)]):
                m = types == t
                if t != "Unresolved" and m.sum() >= 200 and R[m, j].std() > 0 and Pm[m, j].std() > 0:
                    wt.append(spearmanr(R[m, j], Pm[m, j])[0])
            marker_rows.append(dict(slide=s, protein=prot, gene=g, rho_matched_cell=rho_cell[j],
                                    rho_neighbour_8_20um=rho_nb[j],
                                    rho_within_type_median=np.nanmedian(wt) if wt else np.nan,
                                    rna_detect_frac=float((R[:, j] > 0).mean())))

        # per-cell-type pseudobulk (types from the RNA side of each matched pair)
        df = pd.DataFrame(np.c_[Rall[ia], np.asarray(p[:, prots].X.todense())[ib]],
                          columns=[f"r_{g}_{k}" for k, g in enumerate(genes)] + [f"p_{pr}" for pr in prots])
        df["type"] = types
        pbm = df.groupby("type").mean(); n_t = df.groupby("type").size()
        pbm = pbm[(n_t >= 50) & (pbm.index != "Unresolved")]
        pbm.to_csv(OUT / f"{s}_celltype_pseudobulk_matched.csv")
        for j, (prot, g) in enumerate(pairs):
            rr = pbm[f"r_{g}_{j}"].values; ppv = pbm[f"p_{prot}"].values
            type_rows.append(dict(slide=s, protein=prot, gene=g, n_types=len(pbm),
                                  rho_celltype_matched=spearmanr(rr, ppv)[0]))
        # unmatched analogue of the breadth-tier design: RNA types on all RNA cells vs
        # CELESTA types on all protein cells, harmonised to shared coarse names
        H = {"Luminal epithelial": "epithelial", "Basal epithelial": "epithelial",
             "Club/hillock epithelial": "epithelial", "Seminal vesicle/ED epithelium": "epithelial",
             "Fibroblast": "fibroblast", "Smooth muscle": "vascular_smooth_muscle",
             "Endothelial": "endothelial", "Myeloid": "macrophage_monocyte"}
        rt = pd.Series(cl.reindex(np.asarray(r.obs_names))["ref_type"].values).map(H).values
        rdf = pd.DataFrame(Rall, columns=genes); rdf["t"] = rt
        pdf = pd.DataFrame(np.asarray(p[:, prots].X.todense()), columns=prots); pdf["t"] = celesta
        rm = rdf.groupby("t").mean(); pm_ = pdf.groupby("t").mean()
        common = sorted(set(rm.index) & set(pm_.index))
        for j, (prot, g) in enumerate(pairs):
            type_rows[-len(pairs) + j]["rho_celltype_unmatched_celesta"] = spearmanr(
                rm.loc[common].iloc[:, j], pm_.loc[common, prot])[0]
            type_rows[-len(pairs) + j]["n_types_unmatched"] = len(common)
        summary[s]["unmatched_common_types"] = common
        pd.DataFrame({"rna_cell": np.asarray(r.obs_names)[ia], "prt_index": ib, "dist_um": dist,
                      "type": types}).to_parquet(OUT / f"{s}_matched_pairs_3um.parquet")

    rates = pd.DataFrame(rate_rows); rates.to_csv(OUT / "match_rate_vs_tolerance.csv", index=False)
    mk = pd.DataFrame(marker_rows); mk.to_csv(OUT / "per_marker_rho.csv", index=False)
    ty = pd.DataFrame(type_rows); ty.to_csv(OUT / "per_marker_celltype_rho.csv", index=False)
    for s in summary:
        m = mk[mk.slide == s]; t = ty[ty.slide == s]
        summary[s].update(
            median_rho_matched_cell=float(m.rho_matched_cell.median()),
            median_rho_neighbour=float(m.rho_neighbour_8_20um.median()),
            median_rho_within_type=float(m.rho_within_type_median.median()),
            median_rho_celltype_matched=float(t.rho_celltype_matched.median()),
            median_rho_celltype_unmatched=float(t.rho_celltype_unmatched_celesta.median()))
    json.dump(summary, open(OUT / "summary.json", "w"), indent=1, default=float)
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()

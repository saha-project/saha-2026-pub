#!/usr/bin/env python
"""Label-free / independent-annotation check of CosMx 19K vs Xenium 5K composition (PROS A2/A3).

Answers the circularity concern in E_pros_depth analysis 2: there, Xenium labels were kNN-
transferred from CosMx, so per-core composition agreement (median r 0.96/0.97) partly
measures the transfer. Here each platform x slide is annotated on its own:

  own full panel (CosMx 18,934 targets / Xenium 5,001) -> normalize_total + log1p -> 3,000 HVG
  (seurat flavour, per platform) -> scale(max 10) -> PCA 50 -> kNN 15 -> Leiden (res 0.5 / 1.0 /
  2.0; 1.0 declared primary before looking; seed 0)   [same recipe as analysis 1, 01_insilico_1k.py]
  -> per-cluster mean of every marker gene (depth-normalised counts) written out; the
  marker-rule labelling of clusters is done locally in 02_agreement.py (cheap to inspect).
  The marker list is fixed a priori and identical for both platforms. It can only use genes on
  BOTH panels: Xenium Prime 5K lacks most canonical high-abundance markers (KRT8/18/5, KLK3,
  ACTA2, MYH11, DCN, COL1A1, VWF, C1QA, LYZ, CD74, TPSAB1, JCHAIN, IGKC, PTPRC, ...).

No reference, no cross-platform information is used for the labels. Core assignment of cells
(and the Xenium->CosMx registration) is reused from analysis 2 (out/a2/*_cells*.parquet),
which only decides which cells are compared, not what they are called.

Runs on Cayuga (env saha). Writes to OUTDIR; sources are read-only.
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import json, sys
from pathlib import Path
import anndata as ad, numpy as np, pandas as pd, scanpy as sc, scipy.sparse as sp

E = Path(f"{SAHA_DATA_DIR}/analysis/E_pros_depth")
EX = f"{SAHA_DATA_DIR}/release_v2/export"
XR = f"{SAHA_DATA_DIR}/release_v2/zarr"
OUT = E / "label_free" / "out"
SEED = 0
RES = [0.5, 1.0, 2.0]
HVG = 3000

# Same list for both platforms; restricted to genes present on both panels (logged).
MARKERS = {
    "Epithelial": ["EPCAM", "CDH1", "CLDN7", "GRHL2", "ST14", "EHF", "NKX3-1", "HOXB13", "FOXA1", "TMPRSS2", "AR", "TP63"],
    "Fibroblast/muscle": ["PDGFRA", "PDGFRB", "SFRP4", "DPT", "THY1", "COL5A1", "MYLK", "SYNPO2", "SMTN", "KCNMB1", "PLN", "NOTCH3"],
    "Endothelial": ["PECAM1", "CDH5", "PLVAP", "CLDN5", "KDR", "ERG", "TIE1", "TEK", "ROBO4", "EGFL7", "CD93", "CALCRL"],
    "Myeloid/mast": ["CD68", "CD163", "CSF1R", "CD14", "MRC1", "MSR1", "ITGAX", "VSIG4", "KIT", "MS4A2", "HDC", "CMA1"],
    "Plasma": ["MZB1", "TNFRSF17", "DERL3", "PRDM1", "POU2AF1", "IRF4", "SLAMF7", "FKBP11"],
    "T/B": ["CD3E", "CD3G", "CD2", "CD247", "LCK", "CD5", "CD6", "GZMK", "MS4A1", "CD19", "CD79A", "CD79B", "BANK1"],
}

# Coarsening of the analysis-2 transferred/reference CosMx types to the same lineages.
REF2LIN = {"Basal epithelial": "Epithelial", "Club/hillock epithelial": "Epithelial",
           "Luminal epithelial": "Epithelial", "Seminal vesicle/ED epithelium": "Epithelial",
           "Fibroblast": "Fibroblast/muscle", "Smooth muscle": "Fibroblast/muscle",
           "Endothelial": "Endothelial", "Myeloid": "Myeloid/mast", "Mast cell": "Myeloid/mast",
           "Plasma cell": "Plasma"}


def cluster(X, genes, markers, tag):
    a = ad.AnnData(X=sp.csr_matrix(X, dtype=np.float32), var=pd.DataFrame(index=genes))
    sc.pp.normalize_total(a, target_sum=None)
    N = a.X.copy()  # depth-normalised counts, for marker means
    sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, n_top_genes=HVG, flavor="seurat")
    a = a[:, a.var.highly_variable].copy()
    sc.pp.scale(a, max_value=10)
    sc.pp.pca(a, n_comps=50, random_state=SEED)
    sc.pp.neighbors(a, n_neighbors=15, random_state=SEED)
    gi = {g: i for i, g in enumerate(genes)}
    mk = sorted({g for v in markers.values() for g in v})
    Nm = N[:, [gi[g] for g in mk]]
    out, means = {}, []
    for r in RES:
        sc.tl.leiden(a, resolution=r, key_added="leiden", random_state=SEED,
                     flavor="igraph", n_iterations=2, directed=False)
        cl = a.obs.leiden.astype(int).values
        n = cl.max() + 1
        Ind = sp.csr_matrix((np.ones(len(cl)), (cl, np.arange(len(cl)))), shape=(n, len(cl)))
        Ind = sp.diags(1 / np.asarray(Ind.sum(1)).ravel()) @ Ind
        M = pd.DataFrame(np.asarray((Ind @ Nm).todense()), columns=mk)
        means.append(M.assign(res=r, cluster=np.arange(n), n_cells=np.bincount(cl)))
        out[r] = cl
        print(f"  {tag} res {r}: {n} clusters", flush=True)
    return out, pd.concat(means)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    qc = pd.read_parquet(E / "out/a1/cell_labels.parquet").index
    rows, mean_rows, info_all = [], [], {}
    for s in ["A2", "A3"]:
        print("=== slide", s, flush=True)
        c = ad.read_zarr(f"{EX}/SAHA_CosMx_PROS_{s}.zarr/tables/rna")
        c.obs_names = [f"{s}_{i}" for i in c.obs["cell"].astype(str)]
        c = c[c.obs_names.isin(qc)].copy()
        cc = pd.read_parquet(E / f"out/a2/{s}_cosmx_cells_core.parquet")
        assert (cc.index == c.obs_names).all()
        x = ad.read_zarr(f"{XR}/SAHA_XR_PROS_{s}.zarr/tables/table")
        x = x[np.asarray(x.obs.total_counts) >= 20].copy()
        xc = pd.read_parquet(E / f"out/a2/{s}_xenium_cells.parquet")
        assert len(xc) == x.n_obs and np.allclose(xc.total_counts.values, np.asarray(x.obs.total_counts))
        shared = sorted(set(x.var_names) & set(c.var_names[c.var["kind"].astype(str) == "target"]))
        mk = {k: [g for g in v if g in shared] for k, v in MARKERS.items()}
        info_all[s] = dict(n_shared=len(shared), markers_used=mk,
                           markers_missing={k: [g for g in v if g not in shared] for k, v in MARKERS.items()})
        print("  markers missing:", info_all[s]["markers_missing"], flush=True)
        ct = list(c.var_names[c.var["kind"].astype(str) == "target"])
        lc, mc = cluster(c[:, ct].X, ct, mk, f"{s}_cosmx")
        lx, mx = cluster(x.X, list(x.var_names), mk, f"{s}_xenium")
        mean_rows += [mc.assign(slide=s, platform="CosMx"), mx.assign(slide=s, platform="Xenium")]
        info_all[s].update(n_cosmx=int(c.n_obs), n_xenium=int(x.n_obs))
        dc = pd.DataFrame({"slide": s, "platform": "CosMx", "core": cc.core.astype(str).values,
                           "transfer": cc.major.map(REF2LIN).fillna("Unassigned").values,
                           **{f"cl_res{r}": lc[r] for r in RES}})
        inside = (xc.fov.values >= 0) & (xc.core.astype(str).values != "none")
        dx = pd.DataFrame({"slide": s, "platform": "Xenium", "core": np.where(inside, xc.core.astype(str).values, "none"),
                           "transfer": xc.major.map(REF2LIN).fillna("Unassigned").values,
                           **{f"cl_res{r}": lx[r] for r in RES}})
        rows += [dc, dx]
    cells = pd.concat(rows, ignore_index=True)
    cells.to_parquet(OUT / "cell_clusters.parquet")
    pd.concat(mean_rows).to_csv(OUT / "cluster_marker_means.csv", index=False)
    json.dump(info_all, open(OUT / "annotation_info.json", "w"), indent=1)
    # small count table: slide x platform x core x res x cluster x transferred lineage
    cnt = (cells.melt(id_vars=["slide", "platform", "core", "transfer"], value_vars=[f"cl_res{r}" for r in RES],
                      var_name="res", value_name="cluster")
           .groupby(["slide", "platform", "core", "res", "cluster", "transfer"]).size().rename("n").reset_index())
    cnt["res"] = cnt.res.str.removeprefix("cl_res").astype(float)
    cnt.to_csv(OUT / "cluster_core_counts.csv", index=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()

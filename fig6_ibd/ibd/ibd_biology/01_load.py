"""Uniform raw-count inputs for ibd_biology (02_isotype.py, 03_epithelial.py).

Datasets (each with its own published labels; ct_major from B_ibd/cache or source meta):
  C1_CosMx6K      cohort 1 ileum, 8 sections / 6 patients   raw: IBD_integration/SAHA_IBD_RNA.h5ad layers['raw'] (row order = cache, checked by coordinates)
  H_CosMx1K       healthy reference ileum, 12 sections / 4 donors   raw: SAHA_ILE_RNA.h5ad layers['raw']
  C2_CosMx1K      cohort 2, 16 blocks (6 ileum, 10 rectum)  raw: B_ibd/cache/dulai/CosMx_1k_16 mtx
  C2_Xenium377    cohort 2, same 16 blocks                   raw: D_platform/spatial_replicability/cache/Xenium_MT_16 mtx
  C2_CosMx6K / C2_Xenium5K  4 rectum blocks (healthy I0400, 1 non-inflamed, 2 inflamed)  from 00_export_c2_6k5k.R
Units: patient (cohort 1), donor (healthy), block (cohort 2).
Outputs
  ig_cells.parquet  cells with Ig+IGKC+JCHAIN >= 5 raw counts or labelled Plasma: meta, nCount, Ig gene counts
                    (IGHG = IGHG1+IGHG2 on 1K, the single 'IGHG1/2' probe on 6K; IGHG1 separately on 1K only)
  epi_pb.parquet    epithelial pseudobulk per section x set x gene: sum of raw counts, n detecting cells, n cells, total
                    set 'all' = all epithelial-labelled cells; 'interior' = epithelial cells with no non-epithelial
                    (incl. unlabelled) cell centroid within 10 um (spillover control; not available for 6K/5K)
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import os, glob
import numpy as np, pandas as pd, scipy.io, scipy.sparse as sp, anndata as ad
from scipy.spatial import cKDTree

ROOT = f"{SAHA_DATA_DIR}/2025_SAHA"
CR = f"{ROOT}/Analysis/Cell_Resource_2026"
B = f"{CR}/B_ibd"
HERE = os.path.dirname(os.path.abspath(__file__))
CPX, R_INT = 0.1203, 10.0
IGS = ["IGHA1", "IGHG", "IGHG1", "IGHG2", "IGHM", "IGHD", "IGKC", "JCHAIN"]
NC = pd.read_csv(f"{ROOT}/Analysis/IBD_integration/Dulai_IBD_data/NC_compare_11122025_meta.csv", encoding="utf-8-sig")
IG_ROWS, PB_ROWS = [], []


def interior(xy, is_epi):
    """epithelial cells with no non-epithelial centroid within R_INT"""
    out = np.zeros(len(xy), bool)
    if (~is_epi).sum() == 0:
        out[is_epi] = True; return out
    t = cKDTree(xy[~is_epi])
    out[is_epi] = t.query_ball_point(xy[is_epi], R_INT, return_length=True) == 0
    return out


def ig_frame(C, genes):
    g = pd.Index(genes)
    col = lambda n: np.asarray(C[:, g.get_loc(n)].todense()).ravel() if n in g else None
    d = {n: col(n) for n in ["IGHA1", "IGHG1", "IGHG2", "IGHM", "IGHD", "IGKC", "JCHAIN"]}
    if "IGHG1/2" in g:
        d["IGHG"], d["IGHG1"], d["IGHG2"] = col("IGHG1/2"), None, None
    else:
        d["IGHG"] = d["IGHG1"] + d["IGHG2"] if d["IGHG1"] is not None and d["IGHG2"] is not None else None
    n = C.shape[0]
    return pd.DataFrame({k: (v if v is not None else np.full(n, np.nan)) for k, v in d.items()})[IGS]


def add_section(meta, C, genes, xy, lab, do_interior=True):
    """meta: dict (dataset, section, unit, tissue, state); C cells x genes csr raw; lab ct_major str array"""
    C = sp.csr_matrix(C)
    ncount = np.asarray(C.sum(1)).ravel()
    igf = ig_frame(C, genes)
    igsum = igf[["IGHA1", "IGHG", "IGHM", "IGHD", "IGKC", "JCHAIN"]].sum(1).to_numpy()
    keep = (igsum >= 5) | (lab == "Plasma")
    df = igf[keep].assign(nCount=ncount[keep], ct_major=lab[keep], x_um=xy[keep, 0], y_um=xy[keep, 1],
                          **meta)
    IG_ROWS.append(df)
    is_epi = lab == "Epithelial"
    sets = [("all", is_epi)]
    if do_interior:
        sets.append(("interior", interior(xy, is_epi)))
    for name, m in sets:
        E = C[m]
        PB_ROWS.append(pd.DataFrame(dict(meta, set=name, gene=list(genes), sum=np.asarray(E.sum(0)).ravel(),
                                         ndet=np.asarray((E > 0).sum(0)).ravel(), ncell=int(m.sum()))))
    print(meta["dataset"], meta["section"], meta["unit"], meta["tissue"], meta["state"], C.shape,
          "epi", int(is_epi.sum()), "interior", int(sets[-1][1].sum()) if do_interior else "-", "ig-kept", int(keep.sum()), flush=True)


def h5ad_dataset(path, cache, dataset, unit_col):
    a = ad.read_h5ad(path, backed="r")
    genes = list(a.var_names)
    m = pd.read_parquet(f"{B}/cache/{cache}.parquet", columns=["section", "patient", "tissue", "state", "x_um", "y_um", "ct_major"])
    assert len(m) == a.n_obs
    C = sp.vstack([sp.csr_matrix(a.layers["raw"][i:i + 50000]) for i in range(0, a.n_obs, 50000)]).tocsr()
    a.file.close()
    state = "IBD" if dataset.startswith("C1") else "Healthy"
    for sec in m.section.unique():
        ix = np.flatnonzero(m.section.to_numpy() == sec)
        s = m.iloc[ix]
        add_section(dict(dataset=dataset, section=sec, unit=s.patient.iloc[0], tissue="Ileum", state=state),
                    C[ix], genes, s[["x_um", "y_um"]].to_numpy(float), s.ct_major.astype(str).to_numpy())


def mtx_dataset(folder, panel_name, dataset, scale):
    nc = NC[NC.panel == panel_name].set_index("sample_id")
    for f in sorted(glob.glob(f"{folder}/*_counts.mtx"), key=lambda x: int(os.path.basename(x).split("_")[0])):
        sid = int(os.path.basename(f).split("_")[0]); d = f[:-len("_counts.mtx")]
        C = scipy.io.mmread(f).T.tocsr()
        genes = open(f"{d}_genes.txt").read().splitlines(); cells = open(f"{d}_cells.txt").read().splitlines()
        assert C.shape == (len(cells), len(genes)), (sid, C.shape)
        m = pd.read_csv(f"{d}_meta.csv").set_index("cell").loc[cells]
        r = nc.loc[sid]
        add_section(dict(dataset=dataset, section=f"{dataset}_{sid}", unit=r.block.split()[0] + "_" + r.tissue_type,
                         tissue=r.tissue_type, state=r.disease_state),
                    C, genes, m[["x_raw", "y_raw"]].to_numpy(float) * scale, m.ct_major.astype(str).to_numpy())


def rds_export(dataset, prefix, panel_name, scale):
    nc = NC[NC.panel == panel_name].set_index("sample_id")
    for f in sorted(glob.glob(f"{HERE}/cache_c2_6k5k/{prefix}_*_cells.csv.gz")):
        sid = int(os.path.basename(f).split("_")[-2]); r = nc.loc[sid]
        c = pd.read_csv(f)
        genes = [g for g in c.columns if g not in ("cell", "ct_major", "x", "y", "nCount")]
        meta = dict(dataset=dataset, section=f"{dataset}_{sid}", unit=r.block.split()[0] + "_" + r.tissue_type,
                    tissue=r.tissue_type, state=r.disease_state)
        C = sp.csr_matrix(c[genes].to_numpy(float))
        lab = c.ct_major.astype(str).to_numpy()
        igf = ig_frame(C, genes)
        igsum = igf[["IGHA1", "IGHG", "IGHM", "IGHD", "IGKC", "JCHAIN"]].sum(1, min_count=1).fillna(0).to_numpy() \
            if "IGHA1" in genes else np.zeros(len(c))
        keep = (igsum >= 5) | (lab == "Plasma")
        IG_ROWS.append(igf[keep].assign(nCount=c.nCount.to_numpy()[keep], ct_major=lab[keep],
                                        x_um=c.x.to_numpy()[keep] * scale, y_um=c.y.to_numpy()[keep] * scale, **meta))
        pb = pd.read_csv(f.replace("_cells.csv.gz", "_epi_pb.csv"))
        PB_ROWS.append(pb.assign(set="all", **meta)[list(meta) + ["set", "gene", "sum", "ndet", "ncell"]])
        print(dataset, sid, meta["unit"], meta["state"], len(c), "epi", int(pb.ncell.iloc[0]), "Ig genes:", "IGHA1" in genes, flush=True)


if __name__ == "__main__":
    h5ad_dataset(f"{ROOT}/Analysis/IBD_integration/SAHA_IBD_RNA.h5ad", "C1_CosMx6K", "C1_CosMx6K", "patient")
    h5ad_dataset(f"{ROOT}/Data/preprocessed/h5ad/RNA/SAHA_ILE_RNA.h5ad", "SAHA_H_CosMx1K", "H_CosMx1K", "patient")
    mtx_dataset(f"{B}/cache/dulai/CosMx_1k_16", "CosMx 1K", "C2_CosMx1K", CPX)
    mtx_dataset(f"{CR}/D_platform/spatial_replicability/cache/Xenium_MT_16", "Xenium 377 MT", "C2_Xenium377", 1.0)
    rds_export("C2_CosMx6K", "CosMx_6k_4", "CosMx 6k", CPX)
    rds_export("C2_Xenium5K", "Xenium_5K_4", "Xenium 5K", 1.0)
    ig = pd.concat(IG_ROWS, ignore_index=True)
    ig.to_parquet(f"{HERE}/ig_cells.parquet", index=False)
    pb = pd.concat(PB_ROWS, ignore_index=True)
    pb.to_parquet(f"{HERE}/epi_pb.parquet", index=False)
    print("ig_cells", ig.shape, ig.groupby("dataset").size().to_dict())
    print("epi_pb", pb.shape)

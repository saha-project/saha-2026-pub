"""QC-pass accounting for every released acquisition (Referee 2 M8), 2026-11-23. Read-only on the release zarrs.

v1: $SAHA_DATA_DIR/release_v1/saha-v1-*/*.zarr (126 acquisitions).
v2 depth CosMx: 2026_SAHA_data/processed/export/SAHA_CosMx_PROS_{A2,A3}.zarr (tables rna, protein).
Per acquisition: segmented cells; release `qc_pass` (v1) or AtoMx `qcCellsPassed` (v2) where present; cells in
FOVs with qcFlagsFOV == "Pass" where present; a uniform rule for RNA (>= 20 transcripts per cell) so every RNA
acquisition, including TAP and Xenium, gets a comparable number; median transcripts / genes per cell on all and on
QC-pass cells. Per organ x assay: the same, pooled over cells.
Outputs: J/out/qc_per_acquisition.csv, J/out/qc_per_organ.csv
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import glob, os, sys, zarr, numpy as np, pandas as pd
from anndata.io import read_elem
sys.path.insert(0, os.path.dirname(__file__))
from _common import J

R = f"{SAHA_DATA_DIR}/release_v1"
V2 = f"{SAHA_DATA_DIR}/release_v2/export"
MIN_TX = 20
items = [(z, "table", "v1") for z in sorted(glob.glob(f"{R}/saha-v1-*/*.zarr"))]
items += [(f"{V2}/SAHA_CosMx_PROS_{s}.zarr", t, "v2") for s in ["A2", "A3"] for t in ["rna", "protein"]]


def get(g, *names):
    for n in names:  # direct lookup: keys() can miss columns in the v2 exports
        try:
            return np.asarray(read_elem(g[n]))
        except KeyError:
            continue
    return None


rows, cells = [], []
for z, tab, rel in items:
    g = zarr.open(f"{z}/tables/{tab}/obs", mode="r")
    sid = os.path.basename(z)[:-5] + ("" if rel == "v1" else f"_{tab}")
    n = len(read_elem(g[g.attrs["_index"]]))
    assay = "protein" if (sid.startswith("SAHA_CP") or tab == "protein") else "rna"
    tx = get(g, "nCount_RNA", "transcript_counts") if assay == "rna" else None
    ng = get(g, "nFeature_RNA", "n_genes") if assay == "rna" else None
    num = lambda v: None if v is None else pd.to_numeric(pd.Series(v), errors="coerce").to_numpy(float)  # v2 obs hold None
    tx, ng = num(tx), num(ng)
    if tx is not None and ng is None:  # some objects carry no genes-per-cell column
        ng = np.full(len(tx), np.nan)
    qsrc, q = None, None
    for c in ["qc_pass", "qcCellsPassed"]:
        v = get(g, c)
        if v is not None:
            qsrc, q = c, pd.Series(v).astype(str).str.lower().isin(["true", "1", "pass"]).values; break
    fovq = get(g, "qcFlagsFOV")
    fovp = None if fovq is None else pd.Series(fovq).astype(str).eq("Pass").values
    organ = sid.split("_")[2]
    platform = "xenium" if sid.startswith("SAHA_X") else "cosmx"
    panel = get(g, "Panel"); panel = "" if panel is None else str(pd.Series(panel).mode()[0])
    d = dict(release=rel, sample_id=sid, organ=organ, platform=platform, assay=assay, panel=panel, cells=n,
             qc_source=qsrc or "none", qc_pass=int(q.sum()) if q is not None else np.nan,
             fov_pass=int(fovp.sum()) if fovp is not None else np.nan,
             tx_ge20=int((tx >= MIN_TX).sum()) if tx is not None else np.nan)
    if tx is not None:
        d.update(med_tx_all=float(np.nanmedian(tx)), med_genes_all=float(np.nanmedian(ng)))
        if q is not None and q.any():
            d.update(med_tx_qc=float(np.nanmedian(tx[q])), med_genes_qc=float(np.nanmedian(ng[q])))
        if fovp is not None and fovp.any():
            d.update(med_tx_fovpass=float(np.nanmedian(tx[fovp])), med_genes_fovpass=float(np.nanmedian(ng[fovp])))
        cells.append(pd.DataFrame(dict(organ=organ, platform=platform, release=rel, tx=tx.astype(np.float32),
                                       genes=np.asarray(ng, dtype=np.float32),
                                       qc=q.astype(np.float32) if q is not None else np.full(n, np.nan, np.float32),
                                       fovp=fovp.astype(np.float32) if fovp is not None else np.full(n, np.nan, np.float32))))
    rows.append(d); print(d, flush=True)
A = pd.DataFrame(rows); A.to_csv(f"{J}/out/qc_per_acquisition.csv", index=False)
C = pd.concat(cells, ignore_index=True)
org = []
for (o, p, r), c in C.groupby(["organ", "platform", "release"]):
    qc = (c.qc == 1).values; fp = (c.fovp == 1).values
    org.append(dict(organ=o, platform=p, release=r, rna_cells=len(c), qc_flag_cells=int(c.qc.notna().sum()), qc_pass=int(qc.sum()),
                    fov_flag_cells=int(c.fovp.notna().sum()), fov_pass=int(fp.sum()), tx_ge20=int((c.tx >= MIN_TX).sum()),
                    med_tx_all=c.tx.median(), med_genes_all=c.genes.median(),
                    med_tx_qc=c.tx[qc].median() if qc.any() else np.nan, med_genes_qc=c.genes[qc].median() if qc.any() else np.nan,
                    med_tx_fovpass=c.tx[fp].median() if fp.any() else np.nan, med_genes_fovpass=c.genes[fp].median() if fp.any() else np.nan,
                    med_tx_ge20=c.tx[c.tx >= MIN_TX].median(), med_genes_ge20=c.genes[c.tx >= MIN_TX].median()))
pd.DataFrame(org).to_csv(f"{J}/out/qc_per_organ.csv", index=False)
print(A.groupby("release")[["cells", "qc_pass", "fov_pass", "tx_ge20"]].sum())
print("ok")

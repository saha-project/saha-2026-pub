"""Pick negative-control genes for the 6F MMP9 test and extract their log-normalised values, row-aligned to the cache.

CHOICE RULE (fixed before any association with IFN-gamma was computed):
  1. candidates = genes on all five panels (cohort 2 CosMx 6K / Xenium 5K / CosMx 1K, cohort 1 CosMx 6K, healthy
     reference CosMx 1K), excluding negative/system probes;
  2. drop genes with an expected IFN-gamma / immune link or that are part of the 6F model:
     the 16 IFN-gamma field genes, PAN-immune genes, MMP*, HLA-*, CD74, B2M, PSMB8/9/10, TAP*, STAT*, IRF*, GBP*,
     OAS*, MX*, IFI*, IFIT*, ISG*, CIITA, SOCS*, JAK*, IDO*, CXCL*, CCL*, CCR*, CXCR*, IL*, TNF*, IFN*, immunoglobulin
     (IGH*/IGK*/IGL*/JCHAIN), ribosomal (RPL*/RPS*), mitochondrial (MT-*), histocompatibility-related (B2M);
  3. detection rate (raw count > 0) per dataset; distance to MMP9 = mean over the five datasets of
     |log2(det_gene / det_MMP9)|; keep the 5 closest (primary controls). Ranks 6-10 are extracted as a
     sensitivity set.
Log-normalisation as scripts/01_build_cache.py: cohort 1 / cohort 2 6K / 5K use .X of the IBD_Exploration h5ads
(log1p 1e4 on the 2,551 shared genes); healthy reference and cohort 2 1K normalize_total(1e4) over their own panel
then log1p.
Outputs: control_gene_choice.csv (all candidates with distance; chosen flagged), control_lognorm.parquet
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import os, re
import numpy as np, pandas as pd, anndata as ad, scipy.io, scipy.sparse as sp

ROOT = f"{SAHA_DATA_DIR}/2025_SAHA"
EXP = f"{ROOT}/Analysis/IBD_Exploration/outputs"
B = f"{ROOT}/Analysis/Cell_Resource_2026/B_ibd"
HERE = os.path.dirname(os.path.abspath(__file__))
IFNG16 = "STAT1 STAT2 GBP1 GBP5 CXCL9 CXCL10 CXCL11 IRF1 IRF7 IRF8 OAS1 MX1 TAP1 TAP2 IDO1 IFNG".split()
PAN = "CD3E CD4 CD8A CD68 CD163 CD19".split()
EXCL = re.compile(r"^(MMP|HLA-|PSMB(8|9|10)$|TAP|STAT|IRF|GBP|OAS|MX\d|IFI|IFIT|ISG|CIITA$|SOCS|JAK|IDO|CXCL|CCL|CCR|"
                  r"CXCR|IL\d|IL[A-Z]|TNF|IFN|IGH|IGK|IGL|JCHAIN$|RPL|RPS|MT-|CD74$|B2M$|Neg|NegPrb|SystemControl|"
                  r"Negative|BLANK|Unassigned|antisense|DeprecatedCodeword)", re.I)


def lognorm(C):
    C = sp.csr_matrix(C, dtype=np.float32)
    tot = np.asarray(C.sum(1)).ravel(); tot[tot == 0] = 1
    C = sp.diags(1e4 / tot) @ C
    C.data = np.log1p(C.data)
    return C.tocsr()


def stack(X, n=50_000):
    return sp.vstack([sp.csr_matrix(X[i:i + n]) for i in range(0, X.shape[0], n)]).tocsr()


# ---- load raw (for detection) and lognorm (for values), per dataset ----
mats = {}  # ds -> (raw csr, lognorm csr, var names)
for ds, f in [("C2_CosMx6K", "cosmx_c1_spatial"), ("C2_Xenium5K", "xenium_c1_spatial"), ("C1_CosMx6K", "cosmx_c2_spatial")]:
    a = ad.read_h5ad(f"{EXP}/{f}.h5ad", backed="r")
    mats[ds] = (stack(a.layers["counts"]), stack(a.X), list(a.var_names)); a.file.close()
a = ad.read_h5ad(f"{ROOT}/Data/preprocessed/h5ad/RNA/SAHA_ILE_RNA.h5ad", backed="r")
R = stack(a.layers["raw"]); mats["SAHA_H_CosMx1K"] = (R, lognorm(R), list(a.var_names)); a.file.close()
nc = pd.read_csv(f"{ROOT}/Analysis/IBD_integration/Dulai_IBD_data/NC_compare_11122025_meta.csv", encoding="utf-8-sig")
sids = sorted(nc[nc.panel == "CosMx 1K"].sample_id)
gl = {sid: open(f"{B}/cache/dulai/CosMx_1k_16/{sid}_genes.txt").read().splitlines() for sid in sids}
g0 = sorted(set.intersection(*map(set, gl.values())))  # genes on every 1K sample
Rs, Ls = [], []
for sid in sids:
    C = scipy.io.mmread(f"{B}/cache/dulai/CosMx_1k_16/{sid}_counts.mtx").T.tocsr()
    idx = pd.Index(gl[sid]).get_indexer(g0)
    Rs.append(C[:, idx]); Ls.append(lognorm(C)[:, idx])  # normalise over the sample's own panel, then subset
mats["C2_CosMx1K"] = (sp.vstack(Rs).tocsr(), sp.vstack(Ls).tocsr(), g0)

shared = set.intersection(*[set(v[2]) for v in mats.values()])
det = {}
for ds, (R, _, var) in mats.items():
    idx = pd.Index(var).get_indexer(sorted(shared))
    det[ds] = pd.Series(np.asarray((R[:, idx] > 0).mean(0)).ravel(), index=sorted(shared))
det = pd.DataFrame(det)
cand = det[[not EXCL.match(g) and g not in IFNG16 + PAN for g in det.index]]
dist = np.log2(cand / det.loc["MMP9"]).abs().mean(1)
choice = cand.assign(dist_to_MMP9=dist).sort_values("dist_to_MMP9")
choice["chosen"] = False
choice.iloc[:5, choice.columns.get_loc("chosen")] = True
out = pd.concat([det.loc[["MMP9"]].assign(dist_to_MMP9=0.0, chosen=False), choice])
out.to_csv(f"{HERE}/control_gene_choice.csv")
CTRL = list(choice.index[:10])  # 1-5 primary, 6-10 sensitivity
print(f"shared genes: {len(shared)}, candidates after exclusion: {len(cand)}; chosen: {CTRL}")
print(out.head(12).round(4).to_string())

frames = []
for ds, (R, L, var) in mats.items():
    c = pd.read_parquet(f"{B}/cache/{ds}.parquet", columns=["cell", "section", "MMP9"])
    idx = pd.Index(var).get_indexer(["MMP9"] + CTRL)
    M = L[:, idx].toarray()
    assert len(c) == M.shape[0] and np.allclose(M[:, 0], c.MMP9.to_numpy(), atol=1e-4), ds  # alignment check
    frames.append(pd.DataFrame(M[:, 1:], columns=CTRL).assign(cell=c.cell.values, section=c.section.values, dataset=ds))
pd.concat(frames, ignore_index=True).to_parquet(f"{HERE}/control_lognorm.parquet", index=False)

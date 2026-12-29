"""A2: organ-appropriate epithelial gate. The 64-plex has no keratin, but the CosMx protein slides carry PanCK (all)
and CK8/18 (some runs) morphology stains. Gate keratin per section (2-component GMM on log1p mean intensity,
as SCIMAP rescales per image) and recompute 7-lineage kappa against the SAME MaxFuse-matched RNA labels (celltype_mf;
matching was label-free, so changing the protein gate does not change the matching).
  orig   : release SCIMAP phenotype (EpCAM-only epithelium)
  rescue : SCIMAP 'Stroma' cells that are keratin+ (PanCK or CK8/18) -> Epithelial
  keratin: non-immune, non-endothelial cells are Epithelial iff keratin+ (EpCAM ignored), else Stromal
Each with per-section GMM thresholds and, as a sensitivity check, one global threshold over all sections.
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.metrics import cohen_kappa_score

AN = Path(SAHA_DATA_DIR, "analysis"); OUT = AN / "L_confounds/outputs"
PRT_MAP = {"Epithelial": "Epithelial", "Endothelial": "Endothelial", "Stroma": "Stromal", "T Cells": "T", "B Cells": "B",
           "Myeloid": "Myeloid", "Dendritic Cells": "Myeloid", "Immune": "Immune-other"}
RNA_MAP = {"Epithelial": "Epithelial", "Stem": "Epithelial", "Endothelial": "Endothelial", "Mesenchymal-Stromal": "Stromal",
           "Neuronal-Glial": "Stromal", "Lymphoid-T": "T", "Lymphoid-B": "B", "Myeloid": "Myeloid", "Lymphoid-DC": "Myeloid",
           "Lymphoid-Other": "Immune-other", "Immune-Other": "Immune-other", "Lymphoid-Plasma": "Immune-other"}
COARSE = {"Epithelial": "Epithelial", "Endothelial": "Endothelial", "Stromal": "Stromal", "T": "Immune", "B": "Immune",
          "Myeloid": "Immune", "Immune-other": "Immune"}

p = pd.read_parquet(AN / "H_maxfuse/out/prt_cells.parquet")
m = pd.read_parquet(OUT / "cayuga/prt_morph.parquet", columns=["SAHA_cellID", "Mean.PanCK", "Mean.CK8.18"])
p = p.merge(m, on="SAHA_cellID", how="left")
print("morph join rate", p["Mean.PanCK"].notna().mean())
p["lin_p"] = p.phenotype.str.replace("likely-", "", regex=False).map(PRT_MAP)
p["lin_mf"] = p.celltype_mf.map(RNA_MAP)


def gmm_thr(v):
    v = np.log1p(v[np.isfinite(v)]).reshape(-1, 1)
    if len(v) < 1000:
        return np.nan
    sub = v[np.random.default_rng(0).choice(len(v), min(len(v), 200000), replace=False)]
    g = GaussianMixture(2, random_state=0).fit(sub)
    hi = np.argmax(g.means_.ravel()); grid = np.linspace(sub.min(), sub.max(), 2000).reshape(-1, 1)
    post = g.predict_proba(grid)[:, hi]
    lo_mean = g.means_.ravel().min()
    cand = grid[(post > 0.5) & (grid.ravel() > lo_mean)]
    return float(np.expm1(cand.min())) if len(cand) else np.nan


thr = []
for stain in ["Mean.PanCK", "Mean.CK8.18"]:
    glob = gmm_thr(p[stain].values)
    for s, g in p.groupby("SAHA_name"):
        thr.append(dict(stain=stain, SAHA_name=s, organ=g.organ.iloc[0], n=int(g[stain].notna().sum()), thr_section=gmm_thr(g[stain].values), thr_global=glob))
thr = pd.DataFrame(thr); thr.to_csv(OUT / "a2_keratin_thresholds.csv", index=False)
print(thr.round(1).to_string())

IMM = {"T", "B", "Myeloid", "Immune-other"}
rows, comp = [], []
for mode in ["section", "global"]:
    kp = np.zeros(len(p), bool)
    for stain in ["Mean.PanCK", "Mean.CK8.18"]:
        t = thr[thr.stain == stain].set_index("SAHA_name")[f"thr_{mode}"]
        kp |= (p[stain] > p.SAHA_name.map(t)).fillna(False).values
    p[f"ker_{mode}"] = kp
    resc = p.lin_p.where(~((p.lin_p == "Stromal") & kp), "Epithelial")
    ker = p.lin_p.copy(); nonimm = p.lin_p.isin(["Epithelial", "Stromal"])
    ker[nonimm & kp] = "Epithelial"; ker[nonimm & ~kp] = "Stromal"
    for name, lab in [("orig", p.lin_p), ("rescue", resc), ("keratin", ker)]:
        if name == "orig" and mode == "global":
            continue
        for org, idx in p.groupby("organ").groups.items():
            a, b = lab.loc[idx], p.lin_mf.loc[idx]; ok = a.notna() & b.notna()
            rows.append(dict(organ=org, gate=name, thr_mode=mode, n=int(ok.sum()),
                             k7=cohen_kappa_score(a[ok], b[ok]), k4=cohen_kappa_score(a[ok].map(COARSE), b[ok].map(COARSE)),
                             prt_epi_frac=float((a[ok] == "Epithelial").mean()), rna_epi_frac=float((b[ok] == "Epithelial").mean()),
                             prt_stromal_frac=float((a[ok] == "Stromal").mean()), keratin_pos_frac=float(kp[np.asarray(idx)].mean())))
r = pd.DataFrame(rows); r.to_csv(OUT / "a2_regate_kappa.csv", index=False)
print(r.round(3).to_string())
w = r.pivot_table(index="organ", columns=["gate", "thr_mode"], values="k7").round(3)
print(w.to_string()); w.to_csv(OUT / "a2_regate_kappa_wide.csv")

# liver detail: CK8/18-only gate (hepatocytes are CK8/18+) and confusion matrices orig vs rescue
lv = p[p.organ == "LIV"].copy()
t = thr[thr.stain == "Mean.CK8.18"].set_index("SAHA_name").thr_section
ck = (lv["Mean.CK8.18"] > lv.SAHA_name.map(t)).values
lab = lv.lin_p.copy(); nonimm = lab.isin(["Epithelial", "Stromal"]); lab[nonimm & ck] = "Epithelial"; lab[nonimm & ~ck] = "Stromal"
ok = lab.notna() & lv.lin_mf.notna()
print("LIV CK8/18-only gate k7 =", round(cohen_kappa_score(lab[ok], lv.lin_mf[ok]), 3), "prt epi frac", round((lab[ok] == "Epithelial").mean(), 3))
for name, a in [("orig", lv.lin_p), ("CK8/18 gate", lab)]:
    ct = pd.crosstab(a[ok], lv.lin_mf[ok], normalize="index").round(2)
    print(name); print(ct.to_string()); ct.to_csv(OUT / f"a2_LIV_confusion_{name.split()[0].replace('/', '')}.csv")

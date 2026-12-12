"""Cohort 2 lineage composition: independently derived (native) labels vs CosMx->Xenium transferred labels.
(2026-11-19; review point 2: keep label-free, shared-annotation and independent-annotation evidence separate.)

A. 6 cohort 2 ileum blocks: native = each platform's published Northwestern annotation (release stores, per-cell
   extracts in ../extract); transferred = Fig 6C labels (../source_data/all/5b_label_transfer_composition.csv).
B. 16 cohort 2 blocks (ileum + rectum): native per-platform labels collapsed to 6 lineages, CLR (pseudocount 0.5),
   from B_ibd/ibd_biology/axis_block_values.csv.
Statistics: pooled block x lineage Spearman (descriptive; points nested in blocks) and, per lineage, between-block
Spearman (the reviewer-requested within-lineage agreement); n blocks stated. Output: native_labels_summary.csv
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import glob, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
H = Path(SAHA_DATA_DIR, "analysis/D_platform/native_labels")
rows = []

# ---- A: ileum, native fractions from per-cell extracts
fr = []
for f in glob.glob(str(H / "../extract/cells_SAHA_?R_IBD_PD_A1_*_NU01.parquet")):
    d = pd.read_parquet(f, columns=["donor_core", "platform", "cell_type_broad"])
    if not d.donor_core.iloc[0].endswith("ITDF00A"):
        continue
    v = d.cell_type_broad.value_counts(normalize=True)
    fr += [dict(core=d.donor_core.iloc[0], platform=d.platform.iloc[0], lineage=k, frac=x) for k, x in v.items()]
A = pd.DataFrame(fr).pivot_table(index=["core", "lineage"], columns="platform", values="frac", fill_value=0).reset_index()
assert A.core.nunique() == 6, A.core.unique()
r, p = spearmanr(A.cosmx, A.xenium)
rows.append(dict(analysis="A ileum native, pooled", n_blocks=6, n_points=len(A), rho=r, p=p))
for lin, g in A.groupby("lineage"):
    rows.append(dict(analysis=f"A ileum native, {lin}", n_blocks=len(g), n_points=len(g), rho=spearmanr(g.cosmx, g.xenium)[0],
                     p=spearmanr(g.cosmx, g.xenium)[1], cosmx_mean=g.cosmx.mean(), xenium_mean=g.xenium.mean()))
A.to_csv(H / "A_ileum_native_fractions.csv", index=False)

# ---- B: 16 blocks, native CLR per platform
b = pd.read_csv(H / "../../B_ibd/ibd_biology/axis_block_values.csv")
lins = ["Epithelial", "Plasma", "Myeloid", "T/NK", "B", "Stromal"]
L = pd.concat([pd.DataFrame({"unit": b.unit, "tissue": b.tissue, "lineage": l, "cosmx": b[f"CLR_{l}@1K"],
                             "xenium": b[f"CLR_{l}@377"]}) for l in lins])
r, p = spearmanr(L.cosmx, L.xenium)
rows.append(dict(analysis="B 16 blocks native CLR, pooled", n_blocks=16, n_points=len(L), rho=r, p=p))
for lin, g in L.groupby("lineage"):
    rows.append(dict(analysis=f"B 16 blocks native CLR, {lin} (between blocks)", n_blocks=len(g), n_points=len(g),
                     rho=spearmanr(g.cosmx, g.xenium)[0], p=spearmanr(g.cosmx, g.xenium)[1]))
S = pd.DataFrame(rows)
S.round(4).to_csv(H / "native_labels_summary.csv", index=False)
print(S.round(3).to_string())

# ---- C: same 6 ileum blocks, transferred labels (Fig 6C), same statistics for a like-for-like comparison
T = pd.read_csv(H / "../source_data/all/5b_label_transfer_composition.csv")
T = T[T.donor_core.str.endswith("ITDF00A")]
rowsC = [dict(analysis="C ileum transferred, pooled", n_blocks=T.donor_core.nunique(), n_points=len(T),
              rho=spearmanr(T.cosmx, T.xenium)[0], p=spearmanr(T.cosmx, T.xenium)[1])]
for lin, g in T.groupby("cell_type_broad"):
    rowsC.append(dict(analysis=f"C ileum transferred, {lin}", n_blocks=len(g), n_points=len(g),
                      rho=spearmanr(g.cosmx, g.xenium)[0], p=spearmanr(g.cosmx, g.xenium)[1],
                      cosmx_mean=g.cosmx.mean(), xenium_mean=g.xenium.mean()))
S = pd.concat([S, pd.DataFrame(rowsC)], ignore_index=True)
S.round(4).to_csv(H / "native_labels_summary.csv", index=False)
print(pd.DataFrame(rowsC).round(3).to_string())

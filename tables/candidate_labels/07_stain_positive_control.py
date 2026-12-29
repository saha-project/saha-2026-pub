"""Positive control for the same-cell stain test: release labels in GI / prostate acquisitions (labels judged usable),
CD45 immune-vs-non-immune, PanCK epithelial-vs-other, CD68 myeloid-vs-other-immune AUROC. obs only."""
import zarr, numpy as np, pandas as pd
from anndata.io import read_elem
from scipy.stats import mannwhitneyu
from annot_lib import R, P, old_lineage
ACQ = [("saha-v1-appendix", "SAHA_CR_APE_A9_SJ01"), ("saha-v1-colon", "SAHA_CR_COL_A1_SJ01"), ("saha-v1-colon", "SAHA_CR_COL_A1_EC02"),
       ("saha-v1-ileum", "SAHA_CR_ILE_A1_SJ01"), ("saha-v1-stomach", "SAHA_CR_STO_A1_EC03"), ("saha-v1-prostate", "SAHA_CR_PROS_A1_TAP01")]
IMM = {"T/NK", "B", "Plasma", "Myeloid", "Mast", "Granulocyte"}; NON = {"Epithelial", "Endothelial", "Stromal", "Hepatocyte", "Endocrine"}
rows = []
for rec, sid in ACQ:
    o = read_elem(zarr.open(f"{R}/{rec}/{sid}.zarr/tables/table/obs", mode="r"))
    o = o[o.nCount_RNA >= 20]
    L = o.cell_type_broad.astype(str).map(old_lineage).values
    for st, name, pos, neg in [("Mean.CD45", "immune vs non-immune", np.isin(L, list(IMM)), np.isin(L, list(NON))),
                               ("Mean.PanCK", "epithelial vs other", L == "Epithelial", (L != "Epithelial") & (L != "Unresolved")),
                               ("Mean.CD68", "myeloid vs other immune", L == "Myeloid", np.isin(L, list(IMM - {"Myeloid"})))]:
        if st in o and pos.sum() > 30 and neg.sum() > 30:
            v = o[st].values.astype(float)
            rows.append(dict(sample_id=sid, stain=st, test=name, n_pos=int(pos.sum()), n_neg=int(neg.sum()),
                             auroc=mannwhitneyu(v[pos], v[neg]).statistic / (pos.sum() * neg.sum())))
d = pd.DataFrame(rows)
d.to_csv(f"{P}/outputs/stain_auroc_positive_control.csv", index=False)
print(d.round(3).to_string())

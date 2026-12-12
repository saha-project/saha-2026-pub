"""Spatial plausibility per label scheme (run locally on outputs/cells_*.parquet):
homotypic neighbour enrichment (k=10; obs/exp share of same-label neighbours) per lineage, for release / new (R2) /
all-gene (R1) / marker labels. Organ-specific expectations: LN T and B segregate (T-T and B-B > 1, T-B < 1), PANC endocrine
cells cluster in islets, LIV hepatocytes form contiguous plates, BM erythroid islands / granulocyte clusters.
Writes outputs/spatial_homotypic.csv."""
import glob, os, numpy as np, pandas as pd
from scipy.spatial import cKDTree
O = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
rows = []
for f in sorted(glob.glob(f"{O}/cells_SAHA_CR_*.parquet")):
    d = pd.read_parquet(f, columns=["sample_id", "x_px", "y_px", "qc_cell", "release_lineage", "label_broad_call", "allgenes_broad_call", "marker_label", "label_fine_call"])
    q = d[d.qc_cell]
    idx = cKDTree(q[["x_px", "y_px"]].values).query(q[["x_px", "y_px"]].values, k=11)[1][:, 1:]
    for sch in ["release_lineage", "label_broad_call", "allgenes_broad_call", "marker_label", "label_fine_call"]:
        L = q[sch].values
        if (L == "none").all():
            continue
        nb = L[idx]
        freq = pd.Series(L).value_counts(normalize=True)
        for a in freq.index:
            if a in ("Unresolved", "none") or freq[a] < 0.002:
                continue
            m = L == a
            same = (nb[m] == a).mean()
            pair = {}
            for b in ["T/NK", "B"]:
                if b in freq.index and b != a:
                    pair[f"enrich_vs_{b}"] = (nb[m] == b).mean() / freq[b]
            rows.append(dict(sample_id=q.sample_id.iloc[0], scheme=sch, label=a, frac=freq[a], homotypic_enrich=same / freq[a], **pair))
r = pd.DataFrame(rows)
r.to_csv(f"{O}/spatial_homotypic.csv", index=False)
pd.set_option("display.width", 250)
print(r[r.scheme != "label_fine_call"].pivot_table(index=["sample_id", "label"], columns="scheme", values="homotypic_enrich").round(2).to_string())
print(r[(r.scheme == "label_fine_call")].sort_values(["sample_id", "frac"], ascending=[True, False]).groupby("sample_id").head(8).round(3).to_string())
lnr = r[r.sample_id.str.contains("LN") & r.label.isin(["T/NK", "B"])]
print(lnr.round(2).to_string())

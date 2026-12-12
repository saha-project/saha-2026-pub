"""Plasma vs B across all healthy CosMx 1K RNA acquisitions.

Cells in scope: release lineage B or Plasma, plus marker-defined plasma cells (Fig 5F rule, unthinned: Ig heavy+light+JCHAIN
>= 10 counts and >= 30% of nCount). Classifier: annot_lib.classify with the Tabula Sapiens lymph-node reference plus
large-intestine plasma cells (IgA-type), so B, IgG-type and IgA-type plasma profiles compete (other lineages kept so
that mislabelled non-B cells are not forced into B/plasma). Output outputs/plasma_b_<sid>.parquet, plasma_b_summary.csv.
"""
import numpy as np, pandas as pd
from annot_lib import P, read_table, classify, summarize_post, ts_lineage, old_lineage, get_ref

ACQ = {"SAHA_CR_APE_A9_EC01": "appendix", "SAHA_CR_APE_A9_SJ01": "appendix", "SAHA_CR_APE_A9_TAP03": "appendix",
       "SAHA_CR_ILE_A1_EC01": "ileum", "SAHA_CR_ILE_A1_SJ01": "ileum", "SAHA_CR_ILE_A1_TAP03": "ileum",
       "SAHA_CR_COL_A1_EC02": "colon", "SAHA_CR_COL_A1_SJ01": "colon", "SAHA_CR_COL_A1_TAP01": "colon",
       "SAHA_CR_STO_A1_EC03": "stomach", "SAHA_CR_LN_A1_EC03": "lymph-node", "SAHA_CR_PANC_A1_EC02": "pancreas-cosmx",
       "SAHA_CR_PANC_A1_SJ01": "pancreas-cosmx", "SAHA_CR_PROS_A1_TAP01": "prostate",
       "SAHA_CR_LIV_A1_TAP01": "liver", "SAHA_CR_LIV_A2_TAP01": "liver"}
IG = ["IGHA1", "IGHA2", "IGHG1", "IGHG2", "IGHG3", "IGHG4", "IGHG", "IGHM", "IGHD", "IGKC", "IGLC1", "IGLC2", "IGLL5", "JCHAIN"]

ln = get_ref("lymph_node")[0]
gp = pd.read_csv(f"{P}/refs/profiles_gut_plasma.csv", index_col=0)
gp = gp.loc[[t for t in gp.index if ts_lineage(t) == "Plasma"]]
gp.index = [f"{t} (large intestine)" for t in gp.index]
prof = pd.concat([ln, gp])
lin_of = {t: ts_lineage(t.replace(" (large intestine)", "")) for t in prof.index}

rows = []
for sid, org in ACQ.items():
    obs, genes, X, ctrl = read_table(f"saha-v1-{org}", sid)
    src = next((c for c in ["cell_type_broad", "cell_type"] if c in obs), None)
    fine = next((c for c in ["cell_type_detailed", "cell_type", "cell_type_broad"] if c in obs), None)
    if src is None:
        continue
    old = obs[src].astype(str).map(old_lineage).values
    oldf = obs[fine].astype(str).map(old_lineage).values
    old = np.where(np.isin(oldf, ["B", "Plasma"]), oldf, old)     # finest label wins for B/plasma
    gi = [i for i, g in enumerate(genes) if g in IG]
    n = obs.nCount_RNA.values
    ig = np.asarray(X[:, gi].sum(1)).ravel()
    mplasma = (ig >= 10) & (ig >= 0.3 * n)
    scope = np.isin(old, ["B", "Plasma"]) | mplasma
    scope &= n >= 20
    if scope.sum() < 50:
        continue
    bg = obs.nCount_negprobes.values[scope] / 20 if "nCount_negprobes" in obs else np.zeros(scope.sum())
    post, prior, eff, used = classify(X[scope], genes, prof, bg)
    d = summarize_post(post, prof.index.values, lin_of)
    d["label_call"] = np.where(d.post_broad >= 0.5, d.label_broad, "Unresolved")
    d.insert(0, "cell", obs["cell"].astype(str).values[scope] if "cell" in obs else obs.index.astype(str)[scope])
    d.insert(1, "sample_id", sid)
    d["release_lineage"] = old[scope]
    d["release_label_fine"] = obs[fine].astype(str).values[scope]
    d["marker_plasma"] = mplasma[scope]
    d["ig_frac"] = (ig / np.maximum(n, 1))[scope]
    d["nCount_RNA"] = n[scope]
    d.to_parquet(f"{P}/outputs/plasma_b_{sid}.parquet", index=False)
    rb, rp, mp = d.release_lineage == "B", d.release_lineage == "Plasma", d.marker_plasma
    rows.append(dict(sample_id=sid, organ=org, ig_genes=len(gi), cells_in_scope=len(d), release_B=int(rb.sum()),
                     release_plasma=int(rp.sum()), marker_plasma=int(mp.sum()),
                     marker_plasma_labelled_B_release=int((mp & rb).sum()),
                     marker_plasma_called_plasma_new=int((mp & (d.label_call == "Plasma")).sum()),
                     release_B_now_plasma=int((rb & (d.label_call == "Plasma")).sum()),
                     release_B_still_B=int((rb & (d.label_call == "B")).sum()),
                     release_plasma_now_B=int((rp & (d.label_call == "B")).sum()),
                     release_B_now_other=int((rb & ~d.label_call.isin(["B", "Plasma", "Unresolved"])).sum()),
                     new_plasma=int((d.label_call == "Plasma").sum()), new_B=int((d.label_call == "B").sum()),
                     median_post_plasma_vs_B=float(d.post_broad[d.label_call.isin(["B", "Plasma"])].median())))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(f"{P}/outputs/plasma_b_summary.csv", index=False)

#!/usr/bin/env python
"""Curated reference cell types/states for PROS A2+A3 from the 19K Leiden res-2.0 clusters,
then panel-vs-panel recovery with an oracle cluster->type mapping (every test cluster is
assigned the reference type it mostly contains). The oracle is the most generous possible
annotation of a test clustering, so any type it still cannot recover is genuinely not
separable by that panel with this pipeline. Runs locally on cell_labels.parquet.

Curation basis: top Wilcoxon DE genes + canonical marker means per cluster
(results/a1/top_de_leiden_19K_r2.0.csv, marker_means_leiden_19K_r2.0.csv).
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import adjusted_rand_score as ARI, normalized_mutual_info_score as NMI

E = Path(SAHA_DATA_DIR, "analysis/E_pros_depth")
LAB = Path(sys.argv[1]) if len(sys.argv) > 1 else E / "results/a1/cell_labels.parquet"
OUT = E / "results/a1"

# r2 cluster -> (type, state). Evidence = top DE genes.
CUR = {
    "4": ("Luminal epithelial", "Luminal NKX3-1+/MME+ (low count)"),
    "16": ("Luminal epithelial", "Luminal KLK3+ GDF15+/NPY+"),
    "18": ("Luminal epithelial", "Luminal KLK3+ ribosomal-high"),
    "23": ("Luminal epithelial", "Luminal KLK3+ MSMB+/TGM4+"),
    "25": ("Luminal epithelial", "Luminal KLK3+ NEFH+ (low count)"),
    "30": ("Luminal epithelial", "Luminal ORM1+/ORM2+/KLK4+"),
    "26": ("Club/hillock epithelial", "Club LTF+/SERPINA3+/LCN2+"),
    "15": ("Club/hillock epithelial", "Hillock/club OLFM4+/KRT13+/PIGR+"),
    "14": ("Club/hillock epithelial", "Hillock/club KRT13+ (low count)"),
    "5": ("Basal epithelial", "Basal KRT15+/KRT5+ (a)"),
    "6": ("Basal epithelial", "Basal KRT15+ (b)"),
    "22": ("Basal epithelial", "Basal KRT15+ (c)"),
    "17": ("Seminal vesicle/ED epithelium", "SV CLU+/SLPI+/SEMG+"),
    "31": ("Seminal vesicle/ED epithelium", "SV SEMG1/2+/MUC6+/PIP+"),
    "32": ("Seminal vesicle/ED epithelium", "SV CST4+/PATE1+ (low count)"),
    "0": ("Smooth muscle", "Smooth muscle MYH11+/ACTG2+"),
    "1": ("Fibroblast", "Fibroblast PTGDS+/CFD+"),
    "21": ("Fibroblast", "Fibroblast COL1A1+/FBLN1+"),
    "27": ("Fibroblast", "Fibroblast COL1A1+/APOE+ (low count)"),
    "9": ("Endothelial", "Endothelial VWF+/PLVAP+"),
    "3": ("Plasma cell", "Plasma cell JCHAIN+/IGKC+"),
    "7": ("Mast cell", "Mast cell TPSB2+/CPA3+/KIT+"),
    "29": ("Myeloid", "Macrophage/DC C1QC+/HLA-DR+"),
    "11": ("Unresolved", "Stromal-like, DUX4/RPS26 background"),
    "12": ("Unresolved", "DUX4/RPS26 background"),
    "2": ("Unresolved", "Low-specificity (no coherent markers)"),
    "13": ("Unresolved", "Low count (median 202 tx), no coherent markers"),
}
TINY = "Unresolved"  # clusters with <20 cells (8,10,19,20,24,28)


def oracle_eval(ref, test):
    """Map each test cluster to its majority ref label; per-label recall/precision/F1."""
    ct = pd.crosstab(test, ref)
    m = ct.idxmax(axis=1)
    pred = pd.Series(test).map(m).values
    rows = []
    for t in sorted(set(ref)):
        tp = ((pred == t) & (ref == t)).sum(); fn = ((pred != t) & (ref == t)).sum()
        fp = ((pred == t) & (ref != t)).sum()
        rec = tp / (tp + fn) if tp + fn else np.nan; prec = tp / (tp + fp) if tp + fp else np.nan
        f1 = 2 * rec * prec / (rec + prec) if tp else 0.0  # no TP -> not recovered
        rows.append(dict(label=t, n=int((ref == t).sum()), recall=rec, precision=prec, f1=f1,
                         n_test_clusters_assigned=int((m == t).sum())))
    return pd.DataFrame(rows), pred


def main():
    cl = pd.read_parquet(LAB)
    r2 = cl["leiden_19K_r2.0"].astype(str)
    cl["ref_type"] = r2.map(lambda c: CUR.get(c, (TINY, "tiny"))[0]).values
    cl["ref_state"] = r2.map(lambda c: CUR.get(c, (TINY, "tiny"))[1]).values
    cl[["ref_type", "ref_state"]].to_parquet(OUT / "ref_types.parquet")
    print(cl.ref_type.value_counts().to_string())
    pd.DataFrame([dict(cluster=k, type=v[0], state=v[1], n=int((r2 == k).sum())) for k, v in CUR.items()]) \
        .to_csv(OUT / "reference_curation.csv", index=False)

    res = cl.ref_type != "Unresolved"
    ref_t = cl.ref_type.values[res]; ref_s = cl.ref_state.values[res]
    panels = ["19K_seed1", "UCC1K", "rand1k_s0", "rand1k_s1", "rand1k_s2"]
    summ, per_t, per_s = [], [], []
    for p in panels:
        for r in ["0.5", "1.0", "2.0"]:
            lab = cl[f"leiden_{p}_r{r}"].astype(str).values[res]
            ev_t, pred_t = oracle_eval(ref_t, lab)
            ev_s, pred_s = oracle_eval(ref_s, lab)
            ev_t["panel"] = p; ev_t["resolution"] = r; ev_s["panel"] = p; ev_s["resolution"] = r
            per_t.append(ev_t); per_s.append(ev_s)
            summ.append(dict(panel=p, resolution=r, n_clusters=len(set(lab)),
                             ARI_type=ARI(ref_t, lab), NMI_type=NMI(ref_t, lab),
                             ARI_state=ARI(ref_s, lab), NMI_state=NMI(ref_s, lab),
                             oracle_acc_type=float((pred_t == ref_t).mean()),
                             oracle_acc_state=float((pred_s == ref_s).mean()),
                             types_recovered_f1_ge_0_5=int((ev_t.f1 >= 0.5).sum()), n_types=len(ev_t),
                             states_recovered_f1_ge_0_5=int((ev_s.f1 >= 0.5).sum()), n_states=len(ev_s)))
    s = pd.DataFrame(summ); s.to_csv(OUT / "oracle_type_state_recovery_summary.csv", index=False)
    pd.concat(per_t).to_csv(OUT / "oracle_per_type.csv", index=False)
    pd.concat(per_s).to_csv(OUT / "oracle_per_state.csv", index=False)
    print(s.to_string())
    # self-check: the reference recovers itself perfectly under the oracle
    ev, _ = oracle_eval(ref_s, ref_s)
    assert np.allclose(ev.f1, 1.0), "oracle_eval broken"


if __name__ == "__main__":
    main()

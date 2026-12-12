"""Per-section composition, lineage co-localization and niche input for the disease-replication analysis.

Datasets (each with its own published labels): cohort 1 CosMx 6K (B_ibd cache), healthy reference CosMx 1K (cache),
cohort 2 CosMx 1K (cache), CosMx 6K, Xenium 5K (cache) and Xenium 377 (D_platform/spatial_replicability cache).
Two lineage schemes:
  fine   (8): Epithelial, Mesenchymal, Endothelial, Myeloid, T/NK, B, Plasma, Neuron - not for cohort 1, whose labels
              have no Endothelial/Neuron and split lymphocytes into B/T/NK inconsistently between sections
  coarse (5): Epithelial, Stromal (Mes+Endo+Neuron), Myeloid, Lymphoid (B+T/NK), Plasma - all datasets
Unlabelled cells (cohort 1 'Unknown') are excluded.
Per section and scheme: lineage counts; neighbourhood enrichment within 30 um (z and log2 O/E vs 100 within-section
label permutations; same statistic as D_platform/spatial_replicability/02_spatial_stats.py, adjacency reused from it);
per-cell coarse-lineage fractions of labelled neighbours within 50 um (self included) for niches (02_contrasts.py).
Outputs: unit_meta.csv, unit_comp.csv, unit_nhood.csv, unit_frac.parquet
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import os, sys, glob, importlib.util
import numpy as np, pandas as pd, scipy.sparse as sp

ROOT = f"{SAHA_DATA_DIR}/2025_SAHA"
CR = f"{ROOT}/Analysis/Cell_Resource_2026"
B = f"{CR}/B_ibd"
SR = f"{CR}/D_platform/spatial_replicability"
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("ss", f"{SR}/02_spatial_stats.py")
ss = importlib.util.module_from_spec(spec); spec.loader.exec_module(ss)  # reuse adjacency(); R_NH = 30, R_NICHE = 50
FINE = ["Epithelial", "Mesenchymal", "Endothelial", "Myeloid", "T/NK", "B", "Plasma", "Neuron"]
COARSE = ["Epithelial", "Stromal", "Myeloid", "Lymphoid", "Plasma"]
TO_C = {"B": "Lymphoid", "T/NK": "Lymphoid", "Mesenchymal": "Stromal", "Endothelial": "Stromal", "Neuron": "Stromal",
        "Epithelial": "Epithelial", "Myeloid": "Myeloid", "Plasma": "Plasma"}
N_PERM, CPX = 100, 0.1203


def nhood(p, lab, K, names, rng):
    ok = (lab[p[:, 0]] >= 0) & (lab[p[:, 1]] >= 0)
    a, b = p[ok, 0], p[ok, 1]
    labelled = np.flatnonzero(lab >= 0)
    count = lambda L: np.bincount(np.minimum(L[a], L[b]) * K + np.maximum(L[a], L[b]), minlength=K * K)
    obs, L, perm = count(lab), lab.copy(), np.empty((N_PERM, K * K))
    for i in range(N_PERM):
        L[labelled] = rng.permutation(lab[labelled]); perm[i] = count(L)
    mu, sd = perm.mean(0), perm.std(0)
    n = np.bincount(lab[labelled], minlength=K)
    out = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for i in range(K):
            for j in range(i, K):
                k = i * K + j
                out.append(dict(l1=names[i], l2=names[j], n1=n[i], n2=n[j], obs=obs[k], exp=mu[k],
                                z=(obs[k] - mu[k]) / sd[k], log2oe=np.log2((obs[k] + 1) / (mu[k] + 1))))
    return out


def sections():
    """yield meta dict, xy (um), fine label array (str)"""
    for ds, cohort, plat in (("C1_CosMx6K", "cohort 1", "CosMx 6K"), ("SAHA_H_CosMx1K", "healthy reference", "CosMx 1K"),
                             ("C2_CosMx1K", "cohort 2", "CosMx 1K"), ("C2_CosMx6K", "cohort 2", "CosMx 6K"),
                             ("C2_Xenium5K", "cohort 2", "Xenium 5K")):
        d = pd.read_parquet(f"{B}/cache/{ds}.parquet", columns=["section", "patient", "block", "tissue", "state", "x_um", "y_um", "ct_major"])
        for sec, s in d.groupby("section", sort=False):
            blk = s.block.iloc[0] if ds != "C2_CosMx1K" else s.block.iloc[0]
            yield dict(dataset=ds, cohort=cohort, platform=plat, section=sec, patient=s.patient.iloc[0], block=blk,
                       tissue=s.tissue.iloc[0], state=s.state.iloc[0]), s[["x_um", "y_um"]].to_numpy(float), s.ct_major.astype(str).to_numpy()
    nc = pd.read_csv(f"{ROOT}/Analysis/IBD_integration/Dulai_IBD_data/NC_compare_11122025_meta.csv", encoding="utf-8-sig")
    nc = nc[nc.panel == "Xenium 377 MT"].set_index("sample_id")
    for f in sorted(glob.glob(f"{SR}/cache/Xenium_MT_16/*_meta.csv"), key=lambda x: int(os.path.basename(x).split("_")[0])):
        sid = int(os.path.basename(f).split("_")[0]); r = nc.loc[sid]
        m = pd.read_csv(f)
        yield dict(dataset="C2_Xenium377", cohort="cohort 2", platform="Xenium 377", section=f"c2_377_{sid}",
                   patient=r.block.split()[0], block=r.block.replace(" ", "_"), tissue=r.tissue_type, state=r.disease_state), \
            m[["x_raw", "y_raw"]].to_numpy(float), m.ct_major.astype(str).to_numpy()


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    META, COMP, NH, FR = [], [], [], []
    for meta, xy, lab in sections():
        p, _ = ss.adjacency(xy, ss.R_NH)
        _, A50 = ss.adjacency(xy, ss.R_NICHE)
        schemes = [("coarse", COARSE, np.array([TO_C.get(x, "NA") for x in lab]))]
        if meta["dataset"] != "C1_CosMx6K":
            schemes.append(("fine", FINE, lab))
        for sch, names, L in schemes:
            codes = pd.Categorical(L, categories=names).codes.astype(int)
            cnt = np.bincount(codes[codes >= 0], minlength=len(names))
            COMP += [dict(meta, scheme=sch, lineage=names[i], n=int(cnt[i])) for i in range(len(names))]
            NH += [dict(meta, scheme=sch, **r) for r in nhood(p, codes, len(names), names, rng)]
            if sch == "coarse":
                ok = codes >= 0
                H = sp.csr_matrix((np.ones(ok.sum(), np.float32), (np.flatnonzero(ok), codes[ok])), shape=(len(codes), 5))
                F = np.asarray(((A50 + sp.eye(len(codes), dtype=np.float32, format="csr")) @ H).todense())
                F = (F / np.maximum(F.sum(1, keepdims=True), 1))[ok].astype(np.float32)
                FR.append(pd.DataFrame(F, columns=COARSE).assign(section=meta["section"], dataset=meta["dataset"], lab=codes[ok]))
        META.append(dict(meta, n_cells=len(lab), n_labelled=int(np.isin(lab, list(TO_C)).sum()),
                         area_mm2=float((np.ptp(xy[:, 0]) * np.ptp(xy[:, 1])) / 1e6)))
        print(meta["dataset"], meta["section"], meta["tissue"], meta["state"], len(lab), flush=True)
    pd.DataFrame(META).to_csv(f"{HERE}/unit_meta.csv", index=False)
    pd.DataFrame(COMP).to_csv(f"{HERE}/unit_comp.csv", index=False)
    pd.DataFrame(NH).to_csv(f"{HERE}/unit_nhood.csv", index=False)
    pd.concat(FR).to_parquet(f"{HERE}/unit_frac.parquet", index=False)

#!/usr/bin/env python
"""Analysis 1: in-silico CosMx 1K from CosMx 19K on the same cells (PROS A2 + A3).

Same pipeline for every gene set: normalize_total -> log1p -> (HVG for 19K) -> scale ->
PCA(50) -> kNN(15) -> Leiden. Reference = 19K Leiden clusters ("states") + marker-based
major types. Compared: UCC 1K subset, 3 random 1K subsets of the 19K panel (size-matched
baseline), and a 19K re-run with a different seed (stochasticity ceiling).
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import json, sys
from pathlib import Path
import anndata as ad, numpy as np, pandas as pd, scanpy as sc, scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score as ARI, normalized_mutual_info_score as NMI
from sklearn.metrics import f1_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

W = Path(f"{SAHA_DATA_DIR}/analysis/E_pros_depth")
EX = f"{SAHA_DATA_DIR}/release_v2/export"
OUT = W / "out" / "a1"
sc.settings.n_jobs = 8
RES = [0.5, 1.0, 2.0]
REF_RES = 1.0

# Prostate marker sets for major-type annotation (applied identically to every gene set;
# markers absent from a panel simply drop out of that panel's score).
MARKERS = {
    "Luminal epithelial": ["KLK3", "KLK2", "ACP3", "ACPP", "NKX3-1", "AR", "MSMB", "TMPRSS2", "FOLH1"],
    "Basal epithelial": ["KRT5", "KRT15", "TP63", "KRT14"],
    "Club/hillock epithelial": ["SCGB1A1", "PIGR", "KRT13", "LCN2", "MMP7"],
    "Neuroendocrine": ["CHGA", "CHGB", "SYP"],
    "Fibroblast": ["DCN", "LUM", "PDGFRA", "COL1A1", "COL1A2", "FBLN1", "C7"],
    "Smooth muscle": ["ACTA2", "MYH11", "DES", "CNN1", "ACTG2", "TAGLN"],
    "Pericyte": ["RGS5", "PDGFRB", "NOTCH3", "KCNJ8"],
    "Endothelial": ["PECAM1", "VWF", "PLVAP", "CDH5", "ENG", "ACKR1"],
    "T cell": ["CD3E", "CD3D", "CD2", "CD247", "TRAC", "IL7R"],
    "CD8 T / NK": ["CD8A", "GZMK", "NKG7", "GNLY", "KLRD1"],
    "B cell": ["MS4A1", "CD79A", "CD19", "BANK1"],
    "Plasma cell": ["JCHAIN", "MZB1", "IGHG1", "IGKC", "XBP1"],
    "Macrophage": ["CD68", "CD163", "C1QA", "C1QB", "APOE", "MRC1"],
    "Dendritic cell": ["CD1C", "CLEC10A", "LAMP3", "FCER1A"],
    "Mast cell": ["TPSAB1", "CPA3", "KIT", "MS4A2"],
    "Neutrophil": ["CSF3R", "FCGR3B", "S100A8"],
    "Adipocyte": ["ADIPOQ", "PLIN1", "LEP"],
    "Nerve/Schwann": ["S100B", "PLP1", "NRXN1", "MPZ"],
}


def expand_ucc(ucc, genes19):
    """Map UCC 1K probe names onto 19K genes. Multi-target probes ('CCL3/L1/L3', 'HBA1/2',
    'MHC I', 'HLA-DRB') map to every constituent the 19K panel measures; a 1K probe counts
    all of them, so summing constituents is the faithful in-silico equivalent."""
    G = set(genes19); out, missing = [], []
    special = {"MHC I": ["HLA-A", "HLA-B", "HLA-C"], "DDX58": ["RIGI", "DDX58"],
               "HLA-DRB": [g for g in genes19 if g.startswith("HLA-DRB")],
               "MAP1LC3B/2": ["MAP1LC3B", "MAP1LC3B2"], "TPSAB1/B2": ["TPSAB1", "TPSB2"],
               "IFNA1/13": ["IFNA1", "IFNA13"], "PF4/V1": ["PF4", "PF4V1"]}
    for p in ucc:
        if p in G:
            out.append(p); continue
        if p in special:
            c = special[p]
        elif "/" in p:
            head, *rest = p.split("/")
            c = [head]
            for r_ in rest:
                if r_.startswith("L") and len(r_) <= 3:          # CCL3/L1 -> CCL3L1
                    c.append(head + r_)
                elif r_.isdigit() or len(r_) <= 2:              # HBA1/2 -> HBA2, KRT6A/B -> KRT6B
                    c.append(head[: len(head) - len(r_)] + r_)
                else:
                    c.append(r_)
        else:
            c = []
        c = [g for g in c if g in G]
        (out.extend(c) if c else missing.append(p))
        if p not in G: print(f"   UCC probe {p} -> {c}", flush=True)
    return sorted(set(out)), missing


def load():
    parts = []
    for s in ["A2", "A3"]:
        a = ad.read_zarr(f"{EX}/SAHA_CosMx_PROS_{s}.zarr/tables/rna")
        print(s, a.shape, "kind:", a.var["kind"].value_counts().to_dict(), flush=True)
        a.obs_names = [f"{s}_{i}" for i in a.obs["cell"].astype(str)]
        a.obs["slide"] = s
        keep = ["slide", "fov", "Core_ID", "nCount_RNA", "nFeature_RNA", "Area.um2", "qcCellsPassed"]
        ist = [c for c in a.obs.columns if "InSituType" in c and c.endswith("clusters")][0]
        a.obs["insitutype"] = s + "_" + a.obs[ist].astype(str)
        a.obs = a.obs[keep + ["insitutype"]].copy()
        a.obs["x_um"] = a.obsm["global"][:, 0] * 0.12031
        a.obs["y_um"] = a.obsm["global"][:, 1] * 0.12031
        parts.append(ad.AnnData(X=a.X, obs=a.obs, var=a.var[["kind"]]))
    a = ad.concat(parts, merge="same")
    a.X = sp.csr_matrix(a.X)
    return a


def pipeline(a_counts, genes, tag, hvg=None, seed=0):
    """Same pipeline for every panel. Returns dict of leiden labels + PCA."""
    x = a_counts[:, genes].copy()
    x.obs = x.obs[[]].copy()
    sc.pp.normalize_total(x, target_sum=None)  # each panel normalised on its own counts
    sc.pp.log1p(x)
    if hvg is not None and x.n_vars > hvg:
        sc.pp.highly_variable_genes(x, n_top_genes=hvg, flavor="seurat")
        x = x[:, x.var.highly_variable].copy()
    sc.pp.scale(x, max_value=10)
    sc.pp.pca(x, n_comps=50, random_state=seed)
    sc.pp.neighbors(x, n_neighbors=15, random_state=seed)
    out = {"pca": x.obsm["X_pca"].astype(np.float32)}
    for r in RES:
        sc.tl.leiden(x, resolution=r, key_added="l", random_state=seed,
                     flavor="igraph", n_iterations=2, directed=False)
        out[r] = x.obs["l"].astype(str).values
        print(f"  {tag} res {r}: {len(set(out[r]))} clusters", flush=True)
    return out


def annotate(a_log, labels, genes_avail):
    """Major type per cluster = argmax of z-scored (across clusters) mean marker expression."""
    gset = set(genes_avail)
    df = pd.DataFrame(index=np.unique(labels))
    for t, ms in MARKERS.items():
        ms = [m for m in ms if m in gset]
        if not ms:
            df[t] = np.nan; continue
        X = a_log[:, ms].X
        m = pd.DataFrame(np.asarray(X.mean(axis=1)).ravel(), columns=["s"]).groupby(labels)["s"].mean()
        df[t] = m
    z = (df - df.mean()) / df.std(ddof=0)
    lab = z.idxmax(axis=1)
    return dict(lab), z


def recovery(ref, test):
    """Per reference cluster: best-matching test cluster, Jaccard, and merge partners."""
    ct = pd.crosstab(ref, test)
    rs, cs = ct.sum(1), ct.sum(0)
    rows = []
    best = ct.idxmax(axis=1)
    for r in ct.index:
        b = best[r]; inter = ct.loc[r, b]
        jac = inter / (rs[r] + cs[b] - inter)
        frac_ref = inter / rs[r]           # fraction of ref cluster in its best test cluster
        purity = inter / cs[b]             # fraction of that test cluster that is this ref cluster
        partners = [o for o in ct.index if o != r and best[o] == b]
        rows.append(dict(ref_cluster=r, n=int(rs[r]), best_test=b, jaccard=jac,
                         frac_in_best=frac_ref, purity_of_best=purity,
                         merged_with=";".join(map(str, partners))))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    a = load()
    a = a[(a.obs.qcCellsPassed.astype(bool)) & (a.obs.nCount_RNA >= 20)].copy()
    genes19 = list(a.var_names[a.var["kind"].astype(str) == "target"])
    ucc = [l.strip() for l in open(W / "out/ucc1k_genes.txt") if l.strip()]
    g1k, missing = expand_ucc(ucc, genes19)
    print(f"cells {a.n_obs}; 19K genes {len(genes19)}; UCC1K {len(ucc)} probes -> {len(g1k)} 19K genes; missing {len(missing)}", flush=True)
    (OUT / "ucc1k_missing_from_19k.txt").write_text("\n".join(missing))

    # --- transcripts per cell --------------------------------------------------------
    X = a.X
    gi = {g: i for i, g in enumerate(a.var_names)}
    i19 = np.array([gi[g] for g in genes19]); i1k = np.array([gi[g] for g in g1k])
    tot19 = np.asarray(X[:, i19].sum(1)).ravel(); tot1k = np.asarray(X[:, i1k].sum(1)).ravel()
    nf19 = np.asarray((X[:, i19] > 0).sum(1)).ravel(); nf1k = np.asarray((X[:, i1k] > 0).sum(1)).ravel()
    tpc = pd.DataFrame({"slide": a.obs.slide.values, "tx_19k": tot19, "tx_1k": tot1k,
                        "genes_19k": nf19, "genes_1k": nf1k, "area_um2": a.obs["Area.um2"].values},
                       index=a.obs_names)
    tpc["frac_1k"] = tpc.tx_1k / tpc.tx_19k
    tpc.to_parquet(OUT / "transcripts_per_cell.parquet")

    rng = np.random.default_rng(0)
    rand_sets = {f"rand1k_s{s}": list(rng.choice(genes19, size=len(g1k), replace=False)) for s in range(3)}
    panels = {"19K": (genes19, 3000, 0), "19K_seed1": (genes19, 3000, 1), "UCC1K": (g1k, None, 0)}
    panels.update({k: (v, None, 0) for k, v in rand_sets.items()})

    res = {}
    for tag, (g, hvg, seed) in panels.items():
        print("pipeline", tag, len(g), flush=True)
        res[tag] = pipeline(a, g, tag, hvg=hvg, seed=seed)

    # log-normalised 19K for marker annotation of every clustering (scores restricted to
    # each panel's genes, so a panel only "sees" the markers it actually measures)
    lg = a[:, genes19].copy(); sc.pp.normalize_total(lg); sc.pp.log1p(lg)

    ref = res["19K"][REF_RES]
    obs = pd.DataFrame(index=a.obs_names)
    obs["slide"] = a.obs.slide.values; obs["fov"] = a.obs.fov.values
    obs["Core_ID"] = a.obs.Core_ID.values; obs["insitutype"] = a.obs.insitutype.values
    major_ref_map, zref = annotate(lg, ref, genes19)
    obs["major_19K"] = pd.Series(ref).map(major_ref_map).values
    zref.to_csv(OUT / "marker_z_19K_clusters.csv")

    rows, rec_all = [], []
    for tag in panels:
        gavail = panels[tag][0]
        for r in RES:
            lab = res[tag][r]
            obs[f"leiden_{tag}_r{r}"] = lab
            rows.append(dict(panel=tag, n_genes=len(gavail), resolution=r,
                             n_clusters=len(set(lab)),
                             ARI_vs_19K_r1=ARI(ref, lab), NMI_vs_19K_r1=NMI(ref, lab),
                             ARI_vs_19K_same_res=ARI(res["19K"][r], lab),
                             NMI_vs_19K_same_res=NMI(res["19K"][r], lab)))
        mm, z = annotate(lg[:, [g for g in gavail]], res[tag][REF_RES], gavail)
        obs[f"major_{tag}"] = pd.Series(res[tag][REF_RES]).map(mm).values
        rec = recovery(ref, res[tag][REF_RES]); rec["panel"] = tag
        rec["ref_major"] = rec.ref_cluster.map(major_ref_map)
        rec_all.append(rec)
    metr = pd.DataFrame(rows)
    # major-type agreement
    maj = []
    for tag in panels:
        maj.append(dict(panel=tag, ARI_major=ARI(obs.major_19K, obs[f"major_{tag}"]),
                        NMI_major=NMI(obs.major_19K, obs[f"major_{tag}"]),
                        acc_major=float((obs.major_19K == obs[f"major_{tag}"]).mean()),
                        n_major_types=obs[f"major_{tag}"].nunique()))
    maj = pd.DataFrame(maj)
    metr.to_csv(OUT / "clustering_agreement.csv", index=False)
    maj.to_csv(OUT / "major_type_agreement.csv", index=False)
    pd.concat(rec_all).to_csv(OUT / "per_cluster_recovery.csv", index=False)
    pd.crosstab(obs.major_19K, obs.major_UCC1K).to_csv(OUT / "major_confusion_19K_vs_UCC1K.csv")
    # InSituType (vendor, 19K-based, per slide) as an external reference
    ist = []
    for tag in panels:
        for s in ["A2", "A3"]:
            m = obs.slide == s
            ist.append(dict(panel=tag, slide=s,
                            ARI_vs_InSituType=ARI(obs.insitutype[m], obs[f"leiden_{tag}_r0.5"][m]),
                            NMI_vs_InSituType=NMI(obs.insitutype[m], obs[f"leiden_{tag}_r0.5"][m])))
    pd.DataFrame(ist).to_csv(OUT / "agreement_vs_insitutype.csv", index=False)

    # --- supervised distinguishability: can each panel's PCs separate the 19K states? ---
    sub = rng.choice(a.n_obs, size=min(60000, a.n_obs), replace=False)
    y = ref[sub]
    vc = pd.Series(y).value_counts(); okc = vc[vc >= 20].index
    keep = np.isin(y, okc); sub, y = sub[keep], y[keep]
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    f1rows = []
    for tag in ["19K", "UCC1K"] + list(rand_sets):
        Xp = res[tag]["pca"][sub]
        pred = cross_val_predict(LogisticRegression(max_iter=2000, n_jobs=8), Xp, y, cv=skf)
        f1 = f1_score(y, pred, average=None, labels=sorted(okc))
        for c, f in zip(sorted(okc), f1):
            f1rows.append(dict(panel=tag, ref_cluster=c, ref_major=major_ref_map[c], f1=f,
                               n=int(vc[c])))
        print(tag, "macroF1", np.mean(f1), flush=True)
    pd.DataFrame(f1rows).to_csv(OUT / "per_state_f1_logreg.csv", index=False)

    obs.to_parquet(OUT / "cell_labels.parquet")
    np.save(OUT / "pca_19K.npy", res["19K"]["pca"]); np.save(OUT / "pca_UCC1K.npy", res["UCC1K"]["pca"])
    json.dump(dict(n_cells=int(a.n_obs), n_genes_19k=len(genes19), n_ucc=len(ucc),
                   n_ucc_on_19k=len(g1k), tx_19k_median=float(np.median(tot19)),
                   tx_1k_median=float(np.median(tot1k)), frac_1k_median=float(np.median(tpc.frac_1k)),
                   frac_1k_pooled=float(tot1k.sum() / tot19.sum()),
                   genes_19k_median=float(np.median(nf19)), genes_1k_median=float(np.median(nf1k))),
              open(OUT / "summary.json", "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()

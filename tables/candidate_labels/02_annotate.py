"""Re-annotate LN / PANC / LIV / BM CosMx 1K RNA acquisitions with Tabula Sapiens references (supervised, Insitutype-style).

Per acquisition writes outputs/cells_<sample_id>.parquet (per-cell candidate labels + confidence + old labels + same-cell
stains) and appends to outputs/acq_summary.csv, outputs/composition.csv, outputs/stain_auroc.csv,
outputs/neighbor_enrichment.csv, outputs/platform_efficiency_<sid>.csv. Release objects are only read.
"""
import sys, numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu
from sklearn.metrics import cohen_kappa_score
from annot_lib import P, read_table, classify, summarize_post, old_lineage, marker_label, LINEAGE_CL, get_ref, informative_genes

ACQ = [("saha-v1-lymph-node", "SAHA_CR_LN_A1_EC03", "lymph_node"),
       ("saha-v1-pancreas-cosmx", "SAHA_CR_PANC_A1_EC02", "pancreas"),
       ("saha-v1-pancreas-cosmx", "SAHA_CR_PANC_A1_SJ01", "pancreas"),
       ("saha-v1-liver", "SAHA_CR_LIV_A1_TAP01", "liver"), ("saha-v1-liver", "SAHA_CR_LIV_A1_TAP02", "liver"),
       ("saha-v1-liver", "SAHA_CR_LIV_A2_TAP01", "liver"), ("saha-v1-liver", "SAHA_CR_LIV_A2_TAP02", "liver"),
       ("saha-v1-bone-marrow", "SAHA_CR_BM_I17_TAP03", "bone_marrow"), ("saha-v1-bone-marrow", "SAHA_CR_BM_I18_TAP03", "bone_marrow"),
       ("saha-v1-bone-marrow", "SAHA_CR_BM_I194082_TAP02", "bone_marrow"), ("saha-v1-bone-marrow", "SAHA_CR_BM_I195889_TAP02", "bone_marrow")]
if len(sys.argv) > 1:
    ACQ = [a for a in ACQ if a[1] in sys.argv[1:]]
O = f"{P}/outputs"
MIN_COUNTS, MIN_POST = 20, 0.5
UM_PER_PX = 0.12028
IMMUNE = {"T/NK", "B", "Plasma", "Myeloid", "Mast", "Granulocyte"}
NONIMM = {"Epithelial", "Hepatocyte", "Endocrine", "Endothelial", "Stromal"}
EPI = {"Epithelial", "Hepatocyte", "Endocrine"}

pd.concat([get_ref(o)[3] for o in ["lymph_node", "pancreas", "liver", "bone_marrow"]]).to_csv(f"{P}/outputs/ref_types_used.csv", index=False)


def auroc(v, pos, neg):
    a, b = v[pos], v[neg]
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 30 or len(b) < 30:
        return np.nan
    return mannwhitneyu(a, b).statistic / (len(a) * len(b))


summ, comp, aur, nbr = [], [], [], []
for rec, sid, organ in ACQ:
    obs, genes, X, ctrl = read_table(rec, sid)
    prof, lin_of, cl_of, _ = get_ref(organ)
    # background: negative-probe counts per probe
    nneg = sum(str(c).lower().startswith("neg") for c in ctrl.columns) if ctrl is not None and hasattr(ctrl, "columns") else 0
    nneg = nneg or 20
    bg = obs["nCount_negprobes"].values / nneg if "nCount_negprobes" in obs else np.zeros(len(obs))
    # primary (R2): informative genes; sensitivity (R1): all shared genes. Both: cluster-level platform efficiency + ambient.
    qc0 = obs["nCount_RNA"].values >= MIN_COUNTS
    ig, art = informative_genes(X[qc0], genes, prof, lin_of)
    post, prior, eff, used = classify(X, genes, prof, bg, use_genes=ig)
    amb_r2 = classify.last_ambient[0]
    post1, _, _, used1 = classify(X, genes, prof, bg)
    amb_r1 = classify.last_ambient[0]
    d1 = summarize_post(post1, prof.index.values, lin_of)
    pd.DataFrame({"gene": eff.index, "efficiency": eff.values}).to_csv(f"{O}/platform_efficiency_{sid}.csv", index=False)
    d = summarize_post(post, prof.index.values, lin_of)
    n = obs["nCount_RNA"].values
    d["label_broad_call"] = np.where((d.post_broad >= MIN_POST) & (n >= MIN_COUNTS), d.label_broad, "Unresolved")
    d["label_fine_call"] = np.where((d.post_fine >= MIN_POST) & (n >= MIN_COUNTS), d.label_fine, "Unresolved")
    d["CL_fine"] = d.label_fine.map(cl_of)
    d["CL_broad"] = d.label_broad.map(LINEAGE_CL)
    d["allgenes_broad_call"] = np.where((d1.post_broad >= MIN_POST) & (n >= MIN_COUNTS), d1.label_broad, "Unresolved")
    d["allgenes_post_broad"] = d1.post_broad.values
    agree = d.label_broad_call.values == d.allgenes_broad_call.values
    # confidence: posterior of the primary model AND agreement with the all-gene sensitivity model
    d["confidence"] = np.select([(d.post_broad >= 0.9) & (n >= MIN_COUNTS) & agree, (d.post_broad >= 0.6) & (n >= MIN_COUNTS)],
                                ["high", "medium"], "low")
    d["marker_label"] = marker_label(X, genes, sorted(set(lin_of.values())))
    d.insert(0, "cell", obs["cell"].astype(str).values if "cell" in obs else obs.index.astype(str))
    d.insert(1, "sample_id", sid)
    d.insert(2, "organ", organ)
    d["fov"] = obs["fov"].values
    d["x_px"], d["y_px"] = obs["CenterX_global_px"].values, obs["CenterY_global_px"].values
    d["nCount_RNA"], d["nFeature_RNA"] = n, obs["nFeature_RNA"].values
    d["qc_cell"] = (n >= MIN_COUNTS) & (obs["qc_pass"].values.astype(bool) if "qc_pass" in obs else True)
    d["qc_fov"] = (obs["qcFlagsFOV"].astype(str).values != "Fail") if "qcFlagsFOV" in obs else True
    for c in ["cell_type_broad", "cell_type", "cell_type_detailed"]:
        d[f"release_{c}"] = obs[c].astype(str).values if c in obs else "none"
    old_src = next((c for c in ["cell_type_broad", "cell_type"] if c in obs), None)
    d["release_lineage"] = obs[old_src].astype(str).map(old_lineage).values if old_src else "none"
    stains = [c for c in obs.columns if c.startswith("Mean.") and c != "Mean.DAPI" and c != "Mean.Membrane"]
    for c in stains:
        d[c] = obs[c].values.astype(float)
    d.to_parquet(f"{O}/cells_{sid}.parquet", index=False)

    q = d[d.qc_cell]
    # ---- composition (QC cells)
    for lab_col in ["label_broad_call", "allgenes_broad_call", "release_lineage", "marker_label", "label_fine_call"]:
        vc = q[lab_col].value_counts()
        for k, v in vc.items():
            comp.append(dict(sample_id=sid, organ=organ, scheme=lab_col, label=k, n=int(v), frac=v / len(q)))
    # ---- same-cell stain validation (independent protein, same cell)
    for scheme in ["label_broad_call", "allgenes_broad_call", "release_lineage", "marker_label"]:
        L = q[scheme].values
        tests = [("Mean.CD45", "immune vs non-immune", np.isin(L, list(IMMUNE)), np.isin(L, list(NONIMM))),
                 ("Mean.PanCK", "epithelial vs other", np.isin(L, list(EPI)), ~np.isin(L, list(EPI)) & (L != "Unresolved")),
                 ("Mean.CK8.18", "epithelial vs other", np.isin(L, list(EPI)), ~np.isin(L, list(EPI)) & (L != "Unresolved")),
                 ("Mean.CD68", "myeloid vs other immune", L == "Myeloid", np.isin(L, list(IMMUNE - {"Myeloid"}))),
                 ("Mean.CD8", "T/NK vs other immune", L == "T/NK", np.isin(L, list(IMMUNE - {"T/NK"})))]
        for st, name, pos, neg in tests:
            if st in q:
                aur.append(dict(sample_id=sid, organ=organ, scheme=scheme, stain=st, test=name, n_pos=int(pos.sum()),
                                n_neg=int(neg.sum()), auroc=auroc(q[st].values, pos, neg)))
    # ---- spatial neighbourhood enrichment (k=10, called QC cells)
    s = q[q.label_broad_call != "Unresolved"]
    if len(s) > 1000:
        xy = s[["x_px", "y_px"]].values * UM_PER_PX
        dist, idx = cKDTree(xy).query(xy, k=11)
        lab = s.label_broad_call.values
        nb = lab[idx[:, 1:]]
        freq = pd.Series(lab).value_counts(normalize=True)
        for a in freq.index:
            m = lab == a
            cnt = pd.Series(nb[m].ravel()).value_counts(normalize=True)
            for b in freq.index:
                nbr.append(dict(sample_id=sid, organ=organ, label=a, neighbor=b, n_label=int(m.sum()),
                                obs_frac=cnt.get(b, 0.0), exp_frac=freq[b],
                                log2_enrich=np.log2((cnt.get(b, 0.0) + 1e-4) / freq[b])))
        med_nn = float(np.median(dist[:, 1]))
    else:
        med_nn = np.nan
    vc = q.label_broad_call.value_counts(normalize=True)
    called = q[q.label_broad_call != "Unresolved"]
    kap = lambda a, b: cohen_kappa_score(a, b) if len(a) > 100 else np.nan
    mk = q.marker_label != "Unresolved"
    summ.append(dict(sample_id=sid, organ=organ, cells=len(d), qc_cells=len(q), qc_cells_fov_pass=int(q.qc_fov.sum()),
                     median_counts_qc=float(q.nCount_RNA.median()), genes_used=len(used),
                     largest_class=vc.index[0], largest_class_frac=round(vc.iloc[0], 3),
                     unresolved_frac=round(vc.get("Unresolved", 0), 3), n_lineages_ge1pct=int((vc.drop("Unresolved", errors="ignore") >= 0.01).sum()),
                     median_post_broad=float(q.post_broad.median()), median_post_fine=float(q.post_fine.median()),
                     frac_high_conf=float((q.confidence == "high").mean()),
                     informative_genes=len(ig), artifact_genes=";".join(art), ambient_r2=amb_r2, ambient_r1=amb_r1,
                     kappa_new_vs_allgenes=kap(q.label_broad_call, q.allgenes_broad_call),
                     kappa_new_vs_marker=kap(q.label_broad_call[mk], q.marker_label[mk]),
                     kappa_release_vs_marker=kap(q.release_lineage[mk], q.marker_label[mk]) if old_src else np.nan,
                     kappa_new_vs_release=kap(q.label_broad_call, q.release_lineage) if old_src else np.nan,
                     median_nn_um=med_nn))
    print(sid, summ[-1], flush=True)
    print(q.label_broad_call.value_counts(normalize=True).round(3).head(12).to_dict(), flush=True)

tag = "_".join(sys.argv[1:]) if len(sys.argv) > 1 else "all"
for name, rows in [("acq_summary", summ), ("composition", comp), ("stain_auroc", aur), ("neighbor_enrichment", nbr)]:
    pd.DataFrame(rows).to_csv(f"{O}/{name}_{tag}.csv", index=False)

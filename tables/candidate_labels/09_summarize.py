"""Per-acquisition label-quality flags and per-organ summary (local; reads M_reannot/outputs, writes
outputs/acq_label_quality.csv and outputs/organ_summary.csv).

Flag rule (applied by hand to the evidence below, n = 11 acquisitions, rationale in the 'evidence' column):
  supported   = >= 1 independent check passes for the lineage (serial-section protein tile rho >= 0.4, or same-cell stain
                AUROC >= 0.7 in a run where the GI positive control passes, or the expected spatial structure), and the
                primary and all-gene models agree (kappa >= 0.5);
  partial     = some lineages pass, others fail or cannot be checked (listed);
  unreliable  = models disagree (kappa < 0.5) and no independent check passes, or compositions are implausible.
"""
import glob, os, pandas as pd

O = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
rd = lambda pat: pd.concat([pd.read_csv(f) for f in glob.glob(f"{O}/{pat}")], ignore_index=True)
a = rd("acq_summary_SAHA_*.csv")
st = rd("stain_auroc_SAHA_*.csv")
pt = pd.read_csv(f"{O}/protein_tile_rho.csv")
sh = pd.read_csv(f"{O}/spatial_homotypic.csv")
comp = rd("composition_SAHA_*.csv")

FLAG = {
    "SAHA_CR_LN_A1_EC03": ("partial", "B, T/NK and plasma compartments supported; myeloid (40%) and T/B subsets not",
                           "B fraction vs serial CD19/CD20 protein per tile rho 0.66/0.48 (release 0.01/0.15); plasma vs CD138 0.42 (0.23); "
                           "T vs CD3 0.30 (0.41); B-B 2.2x and T-B 0.88x neighbour enrichment (release B 1.0x); same-cell stains uninformative "
                           "in EC runs (GI positive control fails in EC); CD68 AUROC for myeloid 0.59 (release 0.68); 78% of FOVs fail FOV QC"),
    "SAHA_CR_PANC_A1_EC02": ("partial", "acinar / ductal / endocrine supported; immune and stromal lineages not",
                             "endocrine 2.5% (beta 1.6%, alpha 0.9%; homotypic enrichment 34x and 42x: islets); release labels carry almost no endocrine cells (1,057 Pancreatic.A.cell); "
                             "serial-protein tile correlations negative for every label set (registration of the TMA grid not trusted); "
                             "same-cell CD45 AUROC 0.54 (release 0.55)"),
    "SAHA_CR_PANC_A1_SJ01": ("partial", "acinar / ductal / endocrine supported; immune lineages not (release myeloid label is better)",
                             "endocrine 3.1% (beta 2.3%, alpha 0.8%; homotypic enrichment 28x and 40x); CD68 AUROC for myeloid 0.52 vs 0.90 for the release label "
                             "(SJ runs pass the GI stain control, so this is a real failure of the new myeloid call); CD45 AUROC 0.48"),
    "SAHA_CR_LIV_A1_TAP01": ("partial", "hepatocyte vs non-parenchymal plausible; not independently validated",
                             "hepatocyte 57% (marker score 98%); stains weak (PanCK AUROC 0.57, CD45 0.49); serial registration 0.50, "
                             "tile correlations |rho| <= 0.23 for every lineage; kappa(R2, R1) 0.46"),
    "SAHA_CR_LIV_A1_TAP02": ("partial", "hepatocyte vs non-parenchymal plausible; not independently validated",
                             "hepatocyte 54% (marker 81%); CK8/18 AUROC 0.60, CD45 0.62; kappa(R2, R1) 0.56; median 54 counts"),
    "SAHA_CR_LIV_A2_TAP01": ("unreliable", "hepatocyte 26%, cholangiocyte 16%, 18% unresolved: implausible",
                             "kappa(R2, R1) 0.31; serial registration failed (0.33); stains at chance"),
    "SAHA_CR_LIV_A2_TAP02": ("unreliable", "33% unresolved; hepatocyte 25%",
                             "kappa(R2, R1) 0.38; CD45 AUROC 0.70 for immune vs non-immune (release 0.54) but PanCK AUROC 0.32 (inverted), CK8/18 0.65; median 50 counts"),
    "SAHA_CR_BM_I17_TAP03": ("unreliable", "candidate labels only; basophil 16% and HSPC 11% implausible",
                             "kappa(R2, R1) 0.48; CD45 AUROC 0.54; serial CD45 vs immune fraction rho 0.58 and CD19 vs B 0.42 "
                             "(registration 0.32); median 43 counts"),
    "SAHA_CR_BM_I18_TAP03": ("unreliable", "candidate labels only", "kappa(R2, R1) 0.58; CD45 AUROC 0.64; serial protein rho <= 0.23 for every lineage"),
    "SAHA_CR_BM_I194082_TAP02": ("unreliable", "candidate labels only", "kappa(R2, R1) 0.64; CD45 AUROC 0.60; no protein section"),
    "SAHA_CR_BM_I195889_TAP02": ("unreliable", "candidate labels only (2,835 QC cells)", "kappa(R2, R1) 0.39; CD45 AUROC 0.55; no protein section"),
}

def stain(sid, scheme, s="Mean.CD45"):
    x = st[(st.sample_id == sid) & (st.scheme == scheme) & (st.stain == s)].auroc
    return round(float(x.iloc[0]), 2) if len(x) and pd.notna(x.iloc[0]) else None

def prot(sid, lin, mk, scheme):
    x = pt[(pt.pair == sid.replace("SAHA_CR_", "")) & (pt.lineage == lin) & (pt.marker == mk) & (pt.scheme == scheme)].rho
    return round(float(x.iloc[0]), 2) if len(x) and pd.notna(x.iloc[0]) else None

rows = []
for _, r in a.iterrows():
    sid = r.sample_id
    f = FLAG[sid]
    rows.append(dict(sample_id=sid, organ=r.organ, qc_cells=r.qc_cells, frac_cells_in_qc_fovs=round(r.qc_cells_fov_pass / r.qc_cells, 3),
                     median_counts_qc=r.median_counts_qc, largest_class_new=r.largest_class, largest_class_frac_new=r.largest_class_frac,
                     unresolved_frac_new=r.unresolved_frac, frac_high_confidence=round(r.frac_high_conf, 3),
                     kappa_primary_vs_allgene=round(r.kappa_new_vs_allgenes, 2), kappa_new_vs_release=round(r.kappa_new_vs_release, 2) if pd.notna(r.kappa_new_vs_release) else None,
                     CD45_auroc_new=stain(sid, "label_broad_call"), CD45_auroc_release=stain(sid, "release_lineage"),
                     CD68_auroc_new=stain(sid, "label_broad_call", "Mean.CD68"), CD68_auroc_release=stain(sid, "release_lineage", "Mean.CD68"),
                     protein_B_CD19_rho_new=prot(sid, "B", "CD19", "label_broad_call"), protein_B_CD19_rho_release=prot(sid, "B", "CD19", "release_lineage"),
                     protein_T_CD3_rho_new=prot(sid, "T/NK", "CD3", "label_broad_call"), protein_T_CD3_rho_release=prot(sid, "T/NK", "CD3", "release_lineage"),
                     label_quality_flag=f[0], usable_scope=f[1], evidence=f[2]))
q = pd.DataFrame(rows).sort_values(["organ", "sample_id"])
q.to_csv(f"{O}/acq_label_quality.csv", index=False)

def comp_str(organ, scheme, n=6):
    c = comp[(comp.organ == organ) & (comp.scheme == scheme)].groupby("label").n.sum()
    c = (c / c.sum()).sort_values(ascending=False)
    return "; ".join(f"{k} {v:.1%}" for k, v in c.head(n).items())

ORG = {
    "lymph_node": ("improved (lineage), still unreliable for myeloid and subsets",
                   "B, T/NK, plasma (zonal structure); B vs plasma",
                   "myeloid share (40%, likely an ambient sink), CD4/CD8/Treg/Tfh, GC B (DZ/LZ), FDC, FRC (no reference profile), endothelial subsets",
                   "B ~ CD19 rho 0.66 (release 0.01), B ~ CD20 0.48 (0.15), plasma ~ CD138 0.42 (0.23), T ~ CD3 0.30 (0.41); same-cell stains uninformative (EC run)"),
    "pancreas": ("improved (fine level); lineage composition was already plausible",
                 "acinar, ductal, endocrine (islet clusters; beta- and alpha-cell profiles)",
                 "alpha / delta / PP separately (alpha 48 reference cells, no delta), immune lineages (T/NK, B, myeloid), stellate vs fibroblast",
                 "serial-protein tile correlations negative for all label sets (registration not trusted); same-cell CD45 at chance; release myeloid tracks CD68 (AUROC 0.90) better than new (0.52)"),
    "liver": ("partially improved in LIV_A1 (two runs); LIV_A2 still unreliable",
              "hepatocyte vs non-parenchymal (A1 only); cholangiocyte clusters",
              "zonation (no reference zonation, release Hep.1-6 are unzoned clusters), Kupffer vs monocyte, LSEC vs other endothelium, stellate vs fibroblast, any lineage in LIV_A2",
              "LIV_A1_TAP01 tile correlations |rho| <= 0.23 for every lineage (registration 0.50); LIV_A2 registration failed; stains weak"),
    "bone_marrow": ("still unreliable (candidate labels only)",
                    "none independently supported; erythroid vs myeloid vs lymphoid at most tentative",
                    "all fine types; HSPC, basophil and megakaryocyte calls (no megakaryocyte reference)",
                    "BM_I17 CD45 ~ immune rho 0.58 and CD19 ~ B 0.42 (registration 0.32); BM_I18 all |rho| <= 0.25; same-cell CD45 AUROC 0.54-0.64"),
}
os_ = []
for o, (verdict, ok, notok, protein) in ORG.items():
    qq = q[q.organ == o]
    os_.append(dict(organ=o, acquisitions=len(qq), qc_cells=int(qq.qc_cells.sum()), median_counts_range=f"{qq.median_counts_qc.min():.0f}-{qq.median_counts_qc.max():.0f}",
                    composition_new=comp_str(o, "label_broad_call"), composition_release=comp_str(o, "release_lineage"),
                    flags="; ".join(f"{s.replace('SAHA_CR_', '')}: {f}" for s, f in zip(qq.sample_id, qq.label_quality_flag)),
                    protein_agreement=protein, resolvable_at_1K=ok, not_resolvable_at_1K=notok, verdict=verdict))
pd.DataFrame(os_).to_csv(f"{O}/organ_summary.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120)
print(q.drop(columns=["evidence", "usable_scope"]).to_string())
print(pd.DataFrame(os_)[["organ", "composition_new", "composition_release", "verdict"]].to_string())

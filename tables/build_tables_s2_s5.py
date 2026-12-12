"""Tables S2-S5 (+ S6 panel gene lists) for the SAHA resource manuscript (v2).

All inputs are read-only analysis/release outputs; this script only writes tables/TableS2.xlsx ... TableS6.xlsx.
Rerun, don't edit the xlsx by hand. Python: python build_tables_s2_s5.py
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

ML = Path(f"{SAHA_DATA_DIR}")
AN = ML / "analysis"
DA = ML / "saha-data-access"
NAT = ML / "nature_2026_upload/Upload/Tables"
REV = ML / "2025_SAHA/revision/Supplementary_Table_Expected_CellTypes.xlsx"
OUT = Path(SAHA_DATA_DIR, "manuscript/tables")


def write(name, sheets, readme):
    """sheets: {sheet: df}; readme: list of (field, description) rows, first sheet of the workbook."""
    with pd.ExcelWriter(OUT / name) as w:
        pd.DataFrame(readme, columns=["field", "description"]).to_excel(w, sheet_name="README", index=False)
        for s, d in sheets.items():
            d.to_excel(w, sheet_name=s, index=False)
    print("wrote", name, {s: len(d) for s, d in sheets.items()})


# =====================================================================  Table S2: runs / processing metadata
t2 = pd.read_excel(NAT / "Table_2.xlsx")
v1 = pd.read_parquet(DA / "data/samples.parquet").assign(release="v1")
v2 = pd.read_parquet(DA / "data/v2/samples.parquet").assign(release="v2-preview (whole-transcriptome prostate sections)")
r2 = pd.read_parquet(DA / "data/v2/runs.parquet").set_index("run_id")
dm = pd.read_csv(DA / "zenodo/dulai/dulai_manifest.csv")

# previous folder name -> current release sample_id
ren = dict(zip(dm.alt_id_option1, dm.sample_id))  # cohort 2 renumbering
ren |= {"SAHA_CR_BM_I19_TAP02": "SAHA_CR_BM_I194082_TAP02", "SAHA_CR_BM_I29_TAP02": "SAHA_CR_BM_I195889_TAP02"}
t2["sample_id"] = t2["Folder Name"].map(lambda s: ren.get(s, s))
t2.loc[(t2["Folder Name"] == "SAHA_CR_IBD_A1_EC04") & (t2["Slide ID"] == "IBD_A2"), "sample_id"] = "SAHA_CR_IBD_A2_EC04"  # duplicated name in Table_2
t2.loc[t2["Folder Name"] == "SAHA_CR_CRC_A1_TAP00", "sample_id"] = "SAHA_CR_CRC_C16_TAP00;SAHA_CR_CRC_C17_TAP00;SAHA_CR_CRC_C18_TAP00"
t2 = t2.assign(sample_id=t2.sample_id.str.split(";")).explode("sample_id")  # one CRC slide -> 3 released acquisitions
t2 = t2.rename(columns={"Folder Name": "previous folder name", "Batch": "batch"})
assert t2.sample_id.is_unique

rel = pd.concat([v1, v2.dropna(axis=1, how="all")], ignore_index=True)
ref = pd.read_csv(AN / "F_pbmc/tables/cosmx_spot_qc.csv").assign(flowcell=lambda d: d.spot.str[0])
pb = (ref.groupby("flowcell").agg(n_cells=("n_cells", "sum")).reset_index()
      .assign(sample_id=lambda d: "PBMC STAMP flow cell " + d.flowcell, release="pbmc-stamp (released at publication)",
              organ="PBMC", condition="healthy", platform="cosmx", assay_type="rna", panel_name="19K (WTx)"))
rel = pd.concat([rel, pb], ignore_index=True)

loc = {"wcm": "WCM", "msk": "MSK-SAIL", "upitt": "University of Pittsburgh"}
s2 = rel.merge(t2, on="sample_id", how="outer", indicator=True)
s2["in_release"] = s2.release.fillna("not in release")
s2["metadata_source"] = np.select(
    [s2._merge == "both", s2._merge == "left_only", s2._merge == "right_only"],
    ["run-metadata table + release tables", "release tables only", "run-metadata table only"], "")
# fill the descriptive columns from the release where Table 2 has no row (never the protocol fields)
s2["run_id"] = s2.batch.fillna(s2.run_id)
s2["Organ"] = s2.Organ.fillna(s2.organ.str.replace("_", " ").str.title().replace({"Pbmc": "PBMC"}))
s2["State"] = s2.State.fillna(s2.condition.str.title())
s2["Slide ID"] = s2["Slide ID"].fillna(s2.slide_id)
s2["Slide ID"] = s2["Slide ID"].replace({"BM_I29-5889": "BM_I19-5889"})  # run-metadata typo; lead confirmed I19 (2026-11-22)
s2["Assay"] = s2.Assay.fillna(s2.platform.map({"cosmx": "CosMx", "xenium": "Xenium"}) + " " + s2.assay_type.map({"rna": "RNA", "protein": "Protein"}))
s2.loc[s2.Assay == "Xenium RNA", "Assay"] = "Xenium"
s2["Panel"] = s2.Panel.fillna(s2.panel_name)
s2["Run location"] = s2["Run location"].fillna(s2.generation_institution.map(loc))
s2.loc[s2["Run location"].isna() & s2.sample_id.str.contains("_TAP0", na=False), "Run location"] = "TAP"
s2["Slide prepared"] = pd.to_datetime(s2["Slide prepared"]).fillna(pd.to_datetime(s2.slide_prepared_date))
s2["Run start date"] = pd.to_datetime(s2["Run start date"]).fillna(pd.to_datetime(s2.processing_date))
v2run = s2.release.str.startswith("v2", na=False)
s2.loc[v2run, "Instrument software"] = s2.loc[v2run, "run_id"].map(r2.instrument_software_version)  # Xenium UP01 4.0.1.4; EC05 not recorded
s2.loc[v2run, "Instrument ID"] = s2.loc[v2run, "run_id"].map(r2.instrument_id)

cols = ["sample_id", "in_release", "previous folder name", "run_id", "Organ", "State", "Tissue type", "Slide ID",
        "Run location", "Assay", "Panel", "Slide prepared", "Run start date", "H&E image (.svs)", "H&E same-slide (.svs)",
        "Fiducial Concentration (%)", "Pre-hybridization storage time", "Hybridization Duration (h.min)",
        "Optional pre-run ON at 4°C", "Pre-bleaching profile", "Cell segmentation profile", "Slide preparation manual",
        "Instrument user manual", "Instrument software", "Instrument ID", "n_fovs", "n_cells", "metadata_source"]
s2 = s2[cols].rename(columns={"n_fovs": "FOVs (release)", "n_cells": "cells (release)"})
for c in ["Slide prepared", "Run start date"]:
    s2[c] = s2[c].dt.date
s2["Instrument software"] = s2["Instrument software"].replace({"Sofware version 1.1": "Software version 1.1", "Sofware version 1.2": "Software version 1.2"})
order = {"v1": 0, "v2-preview (whole-transcriptome prostate sections)": 1, "pbmc-stamp (released at publication)": 2, "not in release": 3}
s2 = s2.sort_values(["in_release", "run_id", "sample_id"], key=lambda c: c.map(order) if c.name == "in_release" else c).reset_index(drop=True)
n_rel = (s2.in_release != "not in release").sum()
assert n_rel == 135, n_rel  # = Table S1 acquisitions (126 v1 + 6 v2 + 3 PBMC flow cells)

s2_readme = [
    ("Scope", "One row per acquisition (one slide or section imaged on one platform; for the independent IBD cohort, one block imaged on one platform). All 135 release "
              "acquisitions of Table S1 (126 v1, 6 whole-transcriptome prostate, 3 PBMC STAMP flow cells) plus run-metadata rows that have no released object."),
    ("sample_id", "Release acquisition ID (data/samples.parquet; data/v2/samples.parquet). PBMC: one row per CosMx flow cell."),
    ("in_release", "v1 / v2-preview (whole-transcriptome prostate sections) / pbmc-stamp (PBMC STAMP, released at publication), or 'not in release' (run-metadata rows without a released object)."),
    ("previous folder name", "Acquisition name used in the SAHA run-metadata table before the release renumbering. Independent IBD cohort (Northwestern) acquisitions were renumbered for the "
              "release (map: saha-data-access zenodo/dulai/dulai_manifest.csv, alt_id_option1); BM_I19/I29_TAP02 became BM_I194082/I195889_TAP02; "
              "the CRC_A1_TAP00 slide is released as three acquisitions (C16, C17, C18); the second 'SAHA_CR_IBD_A1_EC04' row (slide IBD_A2) is SAHA_CR_IBD_A2_EC04."),
    ("run_id", "Run / batch (TAP = pre-commercial 1,000-plex runs, EC = WCM, SJJP = St. Jude, MS = MSK-SAIL, NU = Northwestern, UP = University of Pittsburgh)."),
    ("Organ, State, Tissue type, Slide ID, Run location, Assay, Panel", "From the run-metadata table; filled from the release samples table where it has no row. "
              "State 'Normal' corresponds to the healthy reference in the text."),
    ("Slide prepared, Run start date", "From the run-metadata table; otherwise release slide_prepared_date / processing_date. Blank = not recorded."),
    ("H&E image (.svs), H&E same-slide (.svs)", "Serial-section and same-slide (post-run) H&E file names, run-metadata table."),
    ("Fiducial ... Cell segmentation profile", "CosMx protocol fields, run-metadata table (recorded for WCM and St. Jude CosMx runs only)."),
    ("Slide preparation manual", "Bruker slide-preparation manual and revision (MAN-10159/MAN-10184 RNA, MAN-10185 protein), per acquisition, run-metadata table."),
    ("Instrument user manual, Instrument software", "Bruker CosMx instrument manual (MAN-10161 revision) and software version, run-metadata table; "
              "v2 Xenium (UP01) software and instrument ID from data/v2/runs.parquet."),
    ("FOVs (release), cells (release)", "n_fovs and n_cells from the release samples tables (PBMC: sum over the 12 spots of the flow cell)."),
    ("metadata_source", "Which source supplied the row."),
    ("Blank cells", "Not recorded in any source; nothing was inferred. Protocol fields were not copied between acquisitions of the same run. "
              "Serial section numbers are not recorded in any source table and are not included."),
    ("Sources", "SAHA run-metadata table; release tables data/samples.parquet, data/v2/samples.parquet and data/v2/runs.parquet and the independent IBD cohort manifest "
              "(saha-data-access repository); PBMC STAMP per-spot QC table (analysis code repository)."),
]
write("TableS2.xlsx", {"Acquisitions": s2}, s2_readme)

# =====================================================================  Table S3: expected cell types per organ, checked against the release labels
ex = pd.read_excel(REV, header=2)
note_row = ex.Organ.astype(str).str.startswith("Note")
ex = ex[~note_row].dropna(subset=["Expected Cell Type"]).copy()
ex["Organ"] = ex.Organ.ffill()
ex["expected"] = ~ex.Notes.astype(str).str.contains("Not expected")
eng = pd.DataFrame({"Organ": ["APE (Appendix)", "ILE (Ileum)", "COL (Colon)"], "Expected Cell Type": "Enteric neuron", "expected": True,
                    "Notes": "Release CosMx 1K labels contain 'Adult Glia' and combined 'Neuronal-Glial' classes but no neuron class"})
ex = pd.concat([ex[ex["Expected Cell Type"] != "Enteric neuron"], eng], ignore_index=True)
# internal reviewer notes in the source are not carried into the table
ex["Notes"] = (ex.Notes.astype(str).replace("nan", "")
               .str.replace(r"[,;]?\s*(—\s*)?[A-Z][a-z]+ to (verify|refine)", "", regex=True).str.strip(" ,;—"))
ex["organ"] = ex.Organ.str.extract(r"\((.+)\)")[0].str.lower().str.replace(" ", "_")
four = ex.organ.isin(["lymph_node", "pancreas", "liver", "bone_marrow"])
ex.loc[four, "Notes"] = ex.loc[four, "Notes"].str.replace(r";?\s*[^;]*(confirmed|detected)[^;]*", "", regex=True).str.strip(" ;,")

# labels actually in the release, healthy CosMx 1K RNA acquisitions, finest column per acquisition
cnt = pd.read_csv(AN / "A_verify/t13x_release_celltype_counts.csv")
hk = v1[(v1.platform == "cosmx") & (v1.assay_type == "rna") & (v1.panel_name == "UCC 1K") & (v1.condition == "normal")]
lab = cnt[cnt.sample_id.isin(hk.sample_id) & cnt.label.notna() & (cnt.label.astype(str) != "nan")]
rank = {"cell_type_detailed": 0, "cell_type_fine": 0, "cell_type": 1, "cell_type_broad": 2}
fin = lab.assign(r=lab.column.map(rank)).sort_values("r").groupby("sample_id").column.first()
lab = lab[lab.column == lab.sample_id.map(fin)].merge(hk[["sample_id", "organ"]], on="sample_id")
rl = (lab.groupby(["organ", "label"]).agg(cells=("n", "sum"), acquisitions=("sample_id", "nunique"),
                                          label_columns=("column", lambda c: ";".join(sorted(set(c))))).reset_index()
      .sort_values(["organ", "cells"], ascending=[True, False]))
tot = rl.groupby("organ").cells.sum()

# broad-lineage label quality per organ (cell_type_broad of the same acquisitions; all healthy 1K RNA acquisitions with labels)
br = cnt[cnt.sample_id.isin(hk.sample_id) & (cnt.column == "cell_type_broad")].merge(hk[["sample_id", "organ"]], on="sample_id")
brs = br.assign(label=br.label.fillna("unlabelled")).groupby(["organ", "label"]).n.sum()
top = brs.groupby("organ").apply(lambda x: x.droplevel(0).sort_values().index[-1])
topf = brs.groupby("organ").apply(lambda x: x.max() / x.sum())
# label quality of the re-annotated organs (LN, PANC, LIV, BM) comes from M_reannot (per-acquisition flags, adopted 2026-11-23)
MR = AN / "M_reannot/outputs"
aq = pd.read_csv(MR / "acq_label_quality.csv")
pb = pd.read_csv(MR / "plasma_b_summary.csv").set_index("sample_id").loc["SAHA_CR_LN_A1_EC03"]
assert (pb.marker_plasma_labelled_B_release, pb.marker_plasma, pb.marker_plasma_called_plasma_new) == (22290, 36861, 34393)
cand_flags = aq.groupby("organ")[["sample_id", "label_quality_flag"]].apply(lambda g: "; ".join(f"{a.replace('SAHA_CR_', '')} {f}" for a, f in zip(g.sample_id, g.label_quality_flag)))
QUAL = {o: ((f"release labels not reliable at lineage level (cell_type_broad '{top[o]}' covers {topf[o]:.0%} of cells)" if o in top
             else "no cell-type labels in the release") + f"; candidate labels (M_reannot): {cand_flags[o]}") for o in cand_flags.index}

# expected type -> regex over the release labels of that organ (case-insensitive); a type counts as labelled at >= 0.1% of the organ's cells
PAT = {"Colonocyte": r"colonocyte", "Enterocyte": r"enterocyte", "Goblet cell": r"goblet", "BEST2+ Goblet cell": r"BEST2",
       "BEST4+ epithelial": r"BEST4", "Enteroendocrine cell": r"EEC|enteroendocrine", "Stem cell": r"stem",
       "GC B cell": r"GC\.?.?B", "DZ GC B cell": r"\bDZ\b", "LZ GC B cell": r"\bLZ\b", "Memory B cell": r"memory.?B", "Naive B cell": r"naive.?B",
       "Plasma cell": r"plasma", "Plasmablast": r"plasmablast", "T follicular helper cell": r"Tfh|follicular.?helper",
       "CD4 T cell": r"CD4", "CD8 T cell": r"CD8", "T cell": r"CD4|CD8|Treg|Th1|gdT|Activated\.?T|(?<![a-z])T\.cell|Lymphoid-T|\bT$", "NK cell": r"\bNK",
       "B cell": r"B\.?cell|memory.?B|naive.?B|Lymphoid-B", "Macrophage": r"macrophage", "Kupffer cell (macrophage)": r"kupffer|macrophage",
       "Dendritic cell": r"(?<!F)DC\b|(?<!F)DC\d|(?<!follicular.)dendritic", "Fibroblast": r"fibroblast|stromal \d", "Smooth muscle cell": r"smooth|myocyte|\bSMC",
       "Tuft cell": r"tuft", "Paneth cell": r"paneth", "Enteric neuron": r"neuron",
       "Gastric parietal cell": r"parietal", "Gastric chief cell": r"chief", "Mucous neck cell": r"mucous.?neck", "Foveolar cell": r"foveolar|\bpit\b",
       "Enterochromaffin cell": r"enterochromaffin",
       "Hepatocyte (zone A)": r"zone.?A|periportal.?hep", "Hepatocyte (zone B)": r"zone.?B|midzonal", "Hepatocyte (zone C)": r"zone.?C|pericentral.?hep",
       "Cholangiocyte": r"cholangio", "Stellate cell": r"stellate", "Liver sinusoidal endothelial cell": r"LSEC",
       "Acinar cell": r"acinar", "Ductal cell": r"duct", "Beta cell (Type B)": r"beta", "Alpha cell (Pancreatic A)": r"alpha",
       "Delta cell (Pancreatic D)": r"delta", "Epithelial-unclassified (pancreas)": r"^epithelial",
       "Luminal epithelial cell": r"luminal", "Basal epithelial cell": r"basal", "Neuroendocrine cell": r"neuroendocrine",
       "Stromal cell": r"stromal|mesenchymal", "Club cell": r"club",
       "Follicular dendritic cell": r"FDC|follicular.?dendritic", "Fibroblastic reticular cell": r"FRC|fibroblastic.?reticular",
       "Endothelial cell": r"endothelial", "B cell (LN-unclassified)": r"^B-LN",
       "Hematopoietic stem/progenitor cell": r"HSPC|progenitor", "Erythroid precursor": r"erythro", "Myeloid precursor": r"myeloid.?prec|promyelo",
       "B cell precursor": r"pre.?B|pro.?B", "Megakaryocyte": r"megakaryo", "Mature neutrophil": r"neutrophil"}
missing = set(ex["Expected Cell Type"]) - set(PAT)
assert not missing, missing


def check(r):
    o, t = r.organ, r["Expected Cell Type"]
    g = rl[(rl.organ == o) & rl.label.str.contains(PAT[t], case=False, regex=True)]
    n = int(g.cells.sum()) if len(g) else 0
    f = n / tot[o] if o in tot else np.nan
    status = ("no cell-type labels in the release" if o not in tot else
              "labelled" if f >= 0.001 else "matching label in < 0.1% of cells" if n else "no matching release label")
    if not r.expected:
        status = "not expected in this organ" + ("" if n == 0 else f" (label present: {n} cells)")
    elif status == "labelled" and o in QUAL:
        status = "labelled, organ labels not reliable at lineage level"
    return pd.Series({"release status": status, "matching release labels": "; ".join(g.label.head(8)), "cells with matching label": n,
                      "% of organ's labelled cells": round(100 * f, 2) if f == f else np.nan})


# candidate-label status (M_reannot) for the re-annotated organs; every expected type of those organs must be listed
RES = "resolved at lineage level (candidate labels)"
NR = "not resolved at 1K depth"
CAND = {("lymph_node", "B cell (LN-unclassified)"): "B: " + RES,
        ("lymph_node", "Plasma cell"): f"plasma: {RES}; release labels call {pb.marker_plasma_labelled_B_release:,} of {pb.marker_plasma:,} "
                                       f"marker-defined plasma cells B, candidate labels call {pb.marker_plasma_called_plasma_new:,} plasma",
        ("lymph_node", "Plasmablast"): NR + " (plasma lineage only)",
        ("lymph_node", "NK cell"): "T/NK: " + RES + "; NK not separated from T",
        ("lymph_node", "CD4 T cell"): NR, ("lymph_node", "CD8 T cell"): NR, ("lymph_node", "T follicular helper cell"): NR,
        ("lymph_node", "GC B cell"): NR, ("lymph_node", "DZ GC B cell"): NR, ("lymph_node", "LZ GC B cell"): NR,
        ("lymph_node", "Memory B cell"): NR, ("lymph_node", "Naive B cell"): NR,
        ("lymph_node", "Follicular dendritic cell"): NR + " (no reference profile)", ("lymph_node", "Fibroblastic reticular cell"): NR + " (no reference profile)",
        ("lymph_node", "Dendritic cell"): "not resolved (candidate myeloid calls not usable)",
        ("lymph_node", "Endothelial cell"): "candidate call only; not independently checked",
        ("pancreas", "Acinar cell"): "resolved (candidate labels)", ("pancreas", "Ductal cell"): "resolved (candidate labels)",
        ("pancreas", "Beta cell (Type B)"): "resolved (candidate labels)",
        ("pancreas", "Alpha cell (Pancreatic A)"): "resolved (candidate labels; reference profile from 48 cells of one donor)",
        ("pancreas", "Delta cell (Pancreatic D)"): "not resolved (not in the reference)",
        ("pancreas", "T cell"): "not resolved (candidate immune calls not usable)", ("pancreas", "Macrophage"): "not resolved (candidate immune calls not usable; release myeloid label preferred)",
        ("pancreas", "Fibroblast"): "not resolved (candidate stromal calls not usable)",
        ("pancreas", "Epithelial-unclassified (pancreas)"): "split into acinar and ductal by the candidate labels",
        **{("liver", f"Hepatocyte (zone {z})"): "hepatocyte vs other plausible in LIV_A1 only (candidate labels, not independently validated); zones not resolved" for z in "ABC"},
        **{("liver", t): "not resolved (candidate call only, not validated)" for t in
           ["Cholangiocyte", "Kupffer cell (macrophage)", "Stellate cell", "Liver sinusoidal endothelial cell", "T cell", "NK cell"]}}
for t in ex.loc[(ex.organ == "bone_marrow") & ex.expected, "Expected Cell Type"]:
    CAND[("bone_marrow", t)] = "no validated labels (candidate labels provisional)"
need = {(o, t) for o, t, e in zip(ex.organ, ex["Expected Cell Type"], ex.expected) if o in QUAL and e}
assert need <= set(CAND), need - set(CAND)

ex = pd.concat([ex, ex.apply(check, axis=1)], axis=1)
ex["candidate label status (M_reannot)"] = [CAND.get((o, t), "") for o, t in zip(ex.organ, ex["Expected Cell Type"])]
ex["organ label quality"] = ex.organ.map(lambda o: QUAL.get(o, ""))
ex["_o"] = ex.Organ.map({o: i for i, o in enumerate(dict.fromkeys(ex.Organ))})
ex = ex.sort_values(["_o"], kind="stable")[["Organ", "Expected Cell Type", "release status", "matching release labels",
                                            "cells with matching label", "% of organ's labelled cells", "candidate label status (M_reannot)",
                                            "organ label quality", "Notes"]]
assert not ex.Notes.str.contains(r"\b[A-Z][a-z]+ to (?:verify|refine)\b", regex=True).any()
assert not ex[ex.Organ.str.contains("LN|PANC|LIV|BM")].Notes.str.contains("confirmed|detected").any()
print(ex.groupby("Organ", sort=False)["release status"].value_counts().to_string())

qual = pd.DataFrame({"largest broad lineage": top, "fraction of cells": topf.round(3)}).reset_index(names="organ")
qual["label quality"] = qual.organ.map(lambda o: QUAL.get(o, "plausible"))
qual = pd.concat([qual, pd.DataFrame([{"organ": "bone_marrow", "largest broad lineage": "none", "label quality": QUAL["bone_marrow"]}])],
                 ignore_index=True)

# Cell Ontology: release labels and candidate labels (M_reannot/05_label_to_cl.py; alpha-cell lineage fixed in 11_export_candidate.py)
cl = pd.read_csv(MR / "release_addon/label_to_CL.csv")
rl = rl.merge(cl.loc[cl.label_set == "release v1", ["label", "CL_id", "CL_name", "mapping_level"]], on="label", how="left")
assert rl.mapping_level.notna().all(), rl[rl.mapping_level.isna()].label.tolist()

s3_readme = [
    ("Sheet 'Expected cell types'", "Expected cell types per organ, checked against the cell-type labels of the released healthy CosMx 1K RNA acquisitions, "
                                    "and, for lymph node, pancreas, liver and bone marrow, against the candidate labels released as a supplementary add-on."),
    ("release status", "labelled = a release label matching the type (regular expression on the label name, build_tables_s2_s5.py PAT) covers >= 0.1% of the "
                       "organ's labelled cells; 'labelled, organ labels not reliable at lineage level' = a matching label exists but the organ's release labels are degenerate "
                       "(see 'organ label quality'); 'matching label in < 0.1% of cells'; 'no matching release label'; 'no cell-type labels in the release' (bone marrow); 'not expected in this organ'. "
                       "A matching label name shows that the release carries the label, not that the cells are correctly typed; marker-level validation is not part of this table."),
    ("matching release labels, cells with matching label, % of organ's labelled cells", "Up to eight matching labels (largest first), their summed cells and share of the organ's labelled cells."),
    ("candidate label status (M_reannot)", "Lymph node, pancreas, liver and bone marrow only: whether the reference-based candidate labels (supplementary columns "
                                           "cell_type_candidate*, released alongside the original labels) resolve the type. 'resolved' rests on at least one independent check "
                                           "(serial-section protein, same-cell stain in runs that pass a positive control, or expected spatial structure) and is limited to the "
                                           "acquisitions flagged in sheet 'Label quality per acquisition'. These are candidate labels."),
    ("organ label quality", "Organs whose release labels are not reliable at lineage level (lymph node, pancreas, liver, bone marrow): the largest release broad label and the "
                            "per-acquisition flags of the candidate labels."),
    ("Notes", "Notes from the expected-type list (marker hints and confidence). For lymph node, pancreas, liver and bone marrow, 'confirmed'/'detected' statements of the "
              "source list are removed; resolution is given in 'candidate label status'."),
    ("Plasma vs B (lymph node)", f"Release labels call {pb.marker_plasma_labelled_B_release:,} of {pb.marker_plasma:,} marker-defined plasma cells (immunoglobulin + JCHAIN "
                                 f">= 10 counts and >= 30% of the cell's counts) in the lymph node B; the candidate labels call {pb.marker_plasma_called_plasma_new:,} of them plasma. "
                                 "In healthy gut acquisitions the release plasma-to-B error is small. Ig-based plasma calls at 1K depth can include neighbours of plasma cells."),
    ("Enteric neuron rows", "The release gut labels carry 'Adult Glia' / 'Neuronal-Glial' classes but no neuron class, so enteric neurons are not separated from glia."),
    ("Sheet 'Label quality per organ'", "Largest broad-lineage label (cell_type_broad) and its fraction of cells, healthy CosMx 1K RNA acquisitions with broad labels."),
    ("Sheet 'Label quality per acquisition'", "Candidate labels, 11 acquisitions (lymph node, pancreas, liver, bone marrow): QC cells, median counts, flag "
                                              "(partial / unreliable), usable scope, and the evidence (model agreement kappa, same-cell stain AUROC, serial-protein tile rho)."),
    ("Sheet 'Release labels (healthy 1K)'", "Every cell-type label present in the released healthy CosMx 1K RNA acquisitions (v1, condition normal), "
                                            "using each acquisition's finest label column (cell_type_detailed > cell_type > cell_type_broad); cells summed over acquisitions; "
                                            "CL_id / CL_name / mapping_level from sheet 'label_to_CL'."),
    ("Sheet 'label_to_CL'", "Cell Ontology mapping of every release label (all organs, all label columns) and every candidate label. mapping_level: exact = the label names the "
                            "CL term; parent = a cluster or subtype mapped to its closest parent term; none = no defensible term. Release-label ids resolved by exact name "
                            "match against EBI OLS4; candidate-label ids curated by CELLxGENE with the Tabula Sapiens reference."),
    ("Caveat", "The release labels come from several annotation passes and vocabularies (broad lineages in some organs, clustered 'epithelial-<organ>-NN' in others); "
               "cluster labels map only to a parent Cell Ontology term."),
    ("Sources", "Expected-type list compiled by the authors; release label counts per acquisition (release objects, obs label columns); data/samples.parquet; "
                "candidate labels, flags and Cell Ontology mapping from the re-annotation analysis (M_reannot/outputs)."),
]
write("TableS3.xlsx", {"Expected cell types": ex, "Label quality per organ": qual, "Label quality per acquisition": aq,
                       "Release labels (healthy 1K)": rl, "label_to_CL": cl}, s3_readme)

# =====================================================================  Table S4: cross-platform per-gene calibration
DP = AN / "D_platform"
SPARSE_IN_TEXT = ["LAG3", "FOXP3", "NKG7", "CD8A"]


def per_gene(cohort):
    gc = pd.read_csv(DP / f"source_data/{cohort}/2_gene_concordance.csv").query("pair == '1K∩377'")
    vc = pd.read_csv(DP / f"variance_centered/variance_components_raw_vs_centered_{cohort}.csv")
    d = gc.merge(vc, on="gene", how="outer", validate="1:1")
    d["fold_difference_centred"] = 2 ** d.centred_log2_ratio.abs()
    d["coreXplatform_gt_half_of_centred"] = d.centered_core_x_platform > 0.5
    d["named_in_text"] = d.gene.isin(SPARSE_IN_TEXT)
    keep = ["gene", "n_cores", "mean_cosmx_lcpm", "mean_xenium_lcpm", "median_log2_ratio", "centred_log2_ratio",
            "fold_difference_centred", "frac_cores_pos", "systematic_discordant", "direction", "platform_offset_log",
            "across_core_rho", "median_cosmx_over_bg", "median_xenium_over_bg", "frac_cores_cosmx_detected", "frac_cores_xenium_detected",
            "frac_total_var_removed"]
    terms = ["organ", "core_within_organ", "platform", "core_x_platform", "residual_run"]
    keep += [f"raw_{t}" for t in terms] + [f"centered_{t}" for t in terms] + [f"centered_{t}_of_raw_total" for t in terms]
    keep += ["coreXplatform_gt_half_of_centred", "named_in_text"]
    return d[keep].sort_values("centred_log2_ratio").rename(columns={"frac_cores_pos": "frac_cores_xenium_higher"})


g = per_gene("saha")
gd = per_gene("dulai")
assert len(g) == 121 and g.systematic_discordant.sum() == 27, (len(g), g.systematic_discordant.sum())
assert len(gd) == 119 and gd.systematic_discordant.sum() == 26
caution = g[g.coreXplatform_gt_half_of_centred].sort_values("centered_core_x_platform", ascending=False).gene.tolist()
assert len(caution) == 16 and set(SPARSE_IN_TEXT) <= set(caution), caution
assert abs(g.raw_platform.mean() - 0.41) < 0.005 and abs(g.centered_core_x_platform.mean() - 0.33) < 0.005
both = sorted(set(g[g.systematic_discordant].gene) & set(gd[gd.systematic_discordant].gene))
assert len(both) == 12

# cohort 2 results sheet
lc = pd.read_csv(DP / "frozen_calibration/learning_curve_summary.csv")
mo = pd.read_csv(DP / "frozen_calibration/metrics_observed.csv", index_col=0)
nl = pd.read_csv(DP / "native_labels/native_labels_summary.csv")
k5 = lc.query("source == 'cohort2_only' and k_patients == 5").r_med.item()
fro = mo.loc["frozen_all", "M3_rect_vs_ile_r"]
assert round(k5, 2) == 0.67 and round(fro, 2) == 0.27
res = [dict(analysis="Offset transfer (independent IBD cohort)", quantity="rectum-vs-ileum contrast r, mixed vs within platform",
            setting=f"offsets from {int(r.k_patients)} independent IBD cohort patient(s) ({r.n_cal_blocks:g} blocks), evaluated on the other patients; 200 draws"
            if r.source == "cohort2_only" else f"healthy-reference (SAHA) offsets + {int(r.k_patients)} independent IBD cohort patient(s)",
            value=r.r_med, q10=r.r_q10, n=None, p=None, source="D_platform/frozen_calibration/learning_curve_summary.csv")
       for r in lc.itertuples()]
for m, lbl in [("none", "no calibration"), ("frozen_all", "offsets frozen from the healthy reference (21 cores)"),
               ("frozen_gut", "offsets frozen from healthy gut cores only")]:
    res.append(dict(analysis="Offset transfer (independent IBD cohort)", quantity="rectum-vs-ileum contrast r (16 blocks)", setting=lbl,
                    value=mo.loc[m, "M3_rect_vs_ile_r"], source="D_platform/frozen_calibration/metrics_observed.csv"))
    res.append(dict(analysis="Offset transfer (independent IBD cohort)", quantity="inflamed-vs-non-inflamed contrast r", setting=lbl,
                    value=mo.loc[m, "M3_infl_r"], source="D_platform/frozen_calibration/metrics_observed.csv"))
for r in nl[nl.analysis.str.startswith("A ileum native, pooled")].itertuples():
    res.append(dict(analysis="Lineage composition (independent IBD cohort ileum, native labels)", quantity="Spearman rho CosMx 1K vs Xenium 377, pooled sample x lineage",
                    setting="6 ileum blocks x 8 lineages, each platform's own published annotation", value=r.rho, n=r.n_points, p=r.p,
                    source="D_platform/native_labels/native_labels_summary.csv"))
for r in nl[nl.analysis.str.startswith("B 16")].itertuples():
    res.append(dict(analysis="Between-block lineage share (independent IBD cohort, native labels, CLR)", quantity="Spearman rho CosMx vs Xenium",
                    setting=r.analysis.replace("B 16 blocks native CLR, ", ""), value=r.rho, n=r.n_points, p=r.p,
                    source="D_platform/native_labels/native_labels_summary.csv"))
cxp = spearmanr(g.centered_core_x_platform, g.median_cosmx_over_bg)
assert round(cxp.statistic, 2) == 0.12 and round(cxp.pvalue, 2) == 0.20
res.append(dict(analysis="Core x platform share vs CosMx signal/background (healthy reference)",
                quantity="Spearman rho, per gene: centred core x platform share vs median CosMx signal/background", setting="121 genes",
                value=cxp.statistic, n=121, p=cxp.pvalue, source="this table, sheet 'Per-gene healthy reference' (centered_core_x_platform, median_cosmx_over_bg)"))
res = pd.DataFrame(res)[["analysis", "quantity", "setting", "value", "q10", "n", "p", "source"]]
pl = nl.set_index("analysis").rho
assert round(pl["A ileum native, pooled"], 2) == 0.64
assert round(pl["B 16 blocks native CLR, Plasma (between blocks)"], 2) == 0.62 and round(pl["B 16 blocks native CLR, B (between blocks)"], 2) == 0.52

s4_readme = [
    ("Scope", "Healthy reference: 121 genes shared by CosMx 1K and Xenium 377 and present in every store, 21 cores (APE 4, ILE 4, PANC 12, PROS 1), "
              "35 core x section measurements (adjacent sections). Independent IBD cohort: 119 genes, 16 blocks."),
    ("mean_cosmx_lcpm, mean_xenium_lcpm", "Mean log2 CPM of the core pseudobulk on each platform."),
    ("median_log2_ratio", "Median over cores of log2(Xenium / CosMx) CPM (raw platform offset)."),
    ("centred_log2_ratio", "median_log2_ratio minus the median over all shared genes (removes the panel-wide depth difference)."),
    ("fold_difference_centred", "2^|centred_log2_ratio|; > 4 together with a consistent sign defines a discordant gene."),
    ("frac_cores_xenium_higher", "Fraction of cores with Xenium > CosMx for the gene."),
    ("systematic_discordant, direction", "|centred_log2_ratio| > 2 (> 4-fold) and the same sign in >= 90% of cores; 27/121 healthy, 26/119 independent IBD cohort, 12 in both."),
    ("platform_offset_log", "Per-gene platform offset used for centering: mean ln(1 + CPM) on Xenium minus CosMx (variance-component model scale)."),
    ("across_core_rho", "Spearman rho across cores between platforms for the gene (raw)."),
    ("median_*_over_bg, frac_cores_*_detected", "Gene counts over negative-probe background; detected = > 3x background (Xenium controls missing in the independent IBD cohort). "
                                                "75 of 121 healthy-reference genes are detected in fewer than half of the cores on CosMx 1K: offsets and sample x platform "
                                                "terms of these genes largely reflect the CosMx background floor, and centering does not make them comparable."),
    ("raw_* / centered_*", "Per-gene variance shares, sequential SS from exact nested least-squares fits, terms organ -> core|organ -> platform -> core x platform -> residual (run), "
                           "before and after subtracting the per-gene platform mean. centered_*_of_raw_total: centered SS over the raw total."),
    ("frac_total_var_removed", "Share of per-gene variance removed by centering (healthy mean 0.42)."),
    ("coreXplatform_gt_half_of_centred", "Sample x platform disagreement > 50% of the centered variance (16 genes healthy); most are at or near CosMx 1K background "
                                         "(see frac_cores_cosmx_detected) and should not be compared across platforms."),
    ("named_in_text", "LAG3, FOXP3, NKG7, CD8A (named in the main text)."),
    ("Independent IBD cohort note", "The independent IBD cohort has no replicate runs, so core x platform is not separable and is NaN (it sits in residual_run)."),
    ("Sheet 'Independent IBD and tests'", "Offset-transfer learning curve and frozen-offset results (contrast r between mixed-platform and within-platform "
                                   "rectum-vs-ileum contrasts; value = median over 200 draws, q10 = 10th percentile), between-block lineage-share rho, "
                                   "the independent IBD cohort ileum native-label composition rho, and the core x platform vs CosMx signal/background test. "
                                   "source: analysis output file in the code repository."),
    ("Sources", "Analysis outputs of the cross-platform calibration (code repository, D_platform): per-gene concordance, variance components "
                "raw vs centered, frozen-offset calibration and native-label composition."),
]
write("TableS4.xlsx", {"Per-gene healthy reference": g, "Per-gene independent IBD": gd, "Independent IBD and tests": res}, s4_readme)

# =====================================================================  Table S5: RNA-protein concordance
HM = AN / "H_maxfuse"
m3 = pd.read_csv(HM / "results/M3_per_marker_rho.csv")
pbr = pd.read_csv(HM / "out/rna_pseudobulk.csv")
org = pd.read_parquet(HM / "out/rna_cells.parquet", columns=["SAHA_name", "SAHA_organcode"]).drop_duplicates("SAHA_name")
det = pbr[pbr.stat == "det"].merge(org, on="SAHA_name")
genes = sorted(set(m3.gene) & set(det.columns))
dr = (det.groupby("SAHA_organcode").apply(lambda h: pd.Series(np.average(h[genes], axis=0, weights=h.n), genes), include_groups=False)
      .stack().rename("rna_detect_frac").reset_index().rename(columns={"SAHA_organcode": "organ", "level_1": "gene"}))
nsec = det.groupby("SAHA_organcode").SAHA_name.nunique()
b = m3.merge(dr, on=["organ", "gene"], how="left").rename(columns={"rho": "rho_across_lineages"})
assert len(b) == 513 and round(b.rho_across_lineages.median(), 2) == 0.18
m1 = pd.read_csv(HM / "results/M1_maxfuse_label_agreement.csv").pivot(index="organ", columns="level", values="kappa")
s3m = pd.read_csv(HM / "results/M3_summary_per_organ.csv").set_index("organ")
osum = pd.DataFrame({"kappa_7_lineage": m1["7-lineage"], "kappa_4_compartment": m1["4-compartment"],
                     "median_per_marker_rho": s3m.median_per_marker_rho_across_lineages, "n_lineages": s3m.n_lineages,
                     "n_marker_pairs": s3m.n_pairs, "RNA_sections_in_pseudobulk": nsec,
                     "median_rna_detect_frac": b.groupby("organ").rna_detect_frac.median()})
# per-organ depth of the matched RNA sections (the Figure 3F and S6C x axes)
dep = pd.read_parquet(HM / "out/rna_obs_extra.parquet", columns=["SAHA_organcode", "nCount_RNA", "nFeature_RNA"]).groupby("SAHA_organcode")
osum["median_genes_per_rna_cell"] = dep.nFeature_RNA.median()
osum["median_transcripts_per_rna_cell"] = dep.nCount_RNA.median()
osum = osum.reset_index(names="organ")
k = osum.set_index("organ").kappa_7_lineage
assert k[["APE", "COL", "ILE", "PROS"]].round(2).between(0.29, 0.51).all() and k.drop(["APE", "COL", "ILE", "PROS"]).round(2).between(-0.01, 0.13).all()
# 2026-11-23f: chemistry, QC-pass depth, label evaluability (J_referee2 Task 7) and MaxFuse re-runs with RNA thinning (L_confounds A1/A3)
f3 = pd.read_csv(AN / "J_referee2/outputs/fig3f_per_organ.csv").set_index("organ")
assert (f3.kappa_7lin.round(3) == k.reindex(f3.index).round(3)).all() and (f3.med_genes_all == osum.set_index("organ").median_genes_per_rna_cell.reindex(f3.index)).all()
f3 = f3.rename(columns={"instrument": "RNA_chemistry", "frac_cells_TAP": "frac_rna_cells_pre_commercial", "matched_protein_cells": "n_matched_protein_cells",
                        "release_qc_cells": "release_qc_pass_cells", "med_genes_release_qc": "median_genes_release_qc_pass", "med_tx_release_qc": "median_transcripts_release_qc_pass",
                        "fov_pass_cells_ucc": "fov_qc_pass_cells", "med_genes_fov_pass_ucc": "median_genes_fov_qc_pass", "evaluable_labels": "rna_labels_evaluable",
                        "maxfuse_qc_cells": "maxfuse_qc_cells", "med_genes_maxfuse_qc": "median_genes_maxfuse_qc", "med_tx_maxfuse_qc": "median_transcripts_maxfuse_qc",
                        "med_genes_commercial_only": "median_genes_commercial_cells_only"}).drop(columns=["kappa_7lin", "med_genes_all", "med_tx_all", "rna_cells_fig3f"])
th = pd.read_csv(AN / "L_confounds/outputs/a1_a3_combined.csv").pivot(index="organ", columns="cond")
rr = pd.DataFrame({"rerun_kappa_7_full_depth": th.k7_orig["full"], "rerun_median_transcripts_full_depth": th.med_counts["full"],
                   "rerun_median_match_score": th.med_score["full"], "rerun_frac_protein_matched": th.frac_prt_matched["full"],
                   "rerun_kappa_7_thinned_96": th.k7_orig["t96"], "rerun_kappa_7_thinned_55": th.k7_orig["t55"],
                   "rerun_kappa_7_thinned_55_relabelled": th.k7_pois["t55"], "rerun_median_match_score_thinned_55": th.med_score["t55"]})
assert (rr.rerun_kappa_7_full_depth - k.reindex(rr.index)).abs().max() < 0.045  # re-runs reproduce M1 within +-0.04
dk = (rr.rerun_kappa_7_full_depth - rr.rerun_kappa_7_thinned_55).dropna()
assert set(dk.index) == {"APE", "COL", "ILE", "PROS"} and dk.max() <= 0.05  # thinning to 55 counts lowers kappa by <= 0.05
osum = osum.set_index("organ").join(f3).join(rr).reset_index()
kt_ = osum.set_index("organ")
assert round(spearmanr(kt_.rerun_median_match_score, kt_.kappa_7_lineage).statistic, 2) == 0.98
x7 = kt_.drop(["LN", "BM"]); r7 = spearmanr(x7.median_genes_per_rna_cell, x7.kappa_7_lineage)
assert round(r7.statistic, 2) == 0.86 and round(r7.pvalue, 3) == 0.014  # Figure 3F legend, excl. LN/BM
x5 = kt_[kt_.rna_labels_evaluable.astype(bool)]; r5 = spearmanr(x5.median_genes_per_rna_cell, x5.kappa_7_lineage)
assert len(x5) == 5 and round(r5.statistic, 2) == 0.70 and round(r5.pvalue, 2) == 0.19

EP = AN / "E_pros_depth/results/a3"
dt = pd.read_csv(EP / "per_marker_rho.csv").merge(pd.read_csv(EP / "per_marker_celltype_rho.csv"), on=["slide", "protein", "gene"], validate="1:1")
dt["detected_ge_10pct"] = dt.rna_detect_frac >= 0.1
hi, lo = dt[dt.detected_ge_10pct].rho_celltype_matched, dt[~dt.detected_ge_10pct].rho_celltype_matched
assert (len(hi), len(lo)) == (12, 112) and round(hi.median(), 2) == 0.60 and round(lo.median(), 2) == 0.28
assert round(mannwhitneyu(hi, lo).pvalue, 3) == 0.055 and round((dt.rho_matched_cell > dt.rho_neighbour_8_20um).mean(), 2) == 0.96
kt = osum.set_index("organ")
r3f = spearmanr(kt.median_genes_per_rna_cell, kt.kappa_7_lineage)
assert round(r3f.statistic, 2) == 0.88 and round(r3f.pvalue, 4) == 0.0016  # Figure 3F
# Figure S6G per gene (markers averaged over the two slides): the unit used in the text
pg = dt.groupby("gene").agg(rho=("rho_celltype_matched", "mean"), det=("rna_detect_frac", "mean"))
pgh, pgl = pg[pg.det >= 0.1].rho, pg[pg.det < 0.1].rho
pmw = mannwhitneyu(pgh, pgl)
assert (len(pgh), len(pgl)) == (6, 55) and round(pgh.median(), 2) == 0.53 and round(pgl.median(), 2) == 0.29 and round(pmw.pvalue, 2) == 0.18

s5_readme = [
    ("Sheet 'Atlas per marker x organ'", "Ten-organ atlas (CosMx 1K RNA vs CosMx 64-plex protein, serial sections), 9 organs x 57 protein-gene pairs (513 rows)."),
    ("rho_across_lineages", "Spearman rho between protein and RNA pseudobulk means across harmonized lineages (each modality's own labels; no cell pairing). Pooled median 0.18."),
    ("n_lineages", "Harmonized lineages present in both modalities for the organ (max 7)."),
    ("rna_detect_frac", "Fraction of RNA cells in the organ with >= 1 count of the gene (cell-weighted over all RNA cell types and all RNA sections of the organ in the pseudobulk)."),
    ("Sheet 'Atlas per organ'", "Per organ: Cohen's kappa between the SCIMAP protein lineage and the lineage of the MaxFuse-matched RNA cell (7 lineages and 4 compartments), "
                                  "median per-marker rho, and median RNA detection over the 57 genes. RNA_sections_in_pseudobulk: number of RNA acquisitions pooled in the rho and detection values. "
                                  "median_genes_per_rna_cell, median_transcripts_per_rna_cell: medians over the RNA cells of the matched section (x axes of Figures 3F and S6C; "
                                  "kappa vs genes per cell Spearman rho = 0.88, P = 0.0016, n = 9 organs; without LN and BM 0.86, P = 0.014, n = 7; five organs with evaluable labels 0.70, P = 0.19). "
                                  "The 1-3 protein and 1-4 RNA sections of each organ are pooled."),
    ("RNA_chemistry, frac_rna_cells_pre_commercial", "Pre-commercial 1,000-plex (TAP) or commercial CosMx 1K chemistry of the matched RNA cells; mixed organs give the pre-commercial share."),
    ("n_matched_protein_cells", "Protein cells with a MaxFuse-matched RNA cell (kappa denominator)."),
    ("release_qc_pass_cells, median_*_release_qc_pass", "RNA cells passing the release per-cell QC flag and their median depth (blank: no per-cell flag). In LN the release flag passes every cell."),
    ("fov_qc_pass_cells, median_genes_fov_qc_pass", "Commercial-chemistry RNA cells in FOVs passing AtoMx FOV QC and their median genes per cell."),
    ("maxfuse_qc_cells, median_*_maxfuse_qc", "RNA cells not flagged by QC among the MaxFuse inputs, and their median depth (blank: no flag)."),
    ("median_genes_commercial_cells_only", "Median genes per cell over commercial-chemistry RNA cells only."),
    ("rna_labels_evaluable", "False where the matched RNA label is near-degenerate or labels are unavailable (BM, LN, LIV, PANC; Table S3)."),
    ("rerun_*", "MaxFuse re-run with the original parameters (57 protein-gene pairs, no labels) on 40,000 RNA and 40,000 protein cells per organ: 7-lineage kappa against the release RNA labels at full depth, "
                "after binomial thinning of RNA to 96 and 55 transcripts per cell (deep organs only), and at 55 against labels reassigned on the thinned counts (supervised multinomial, full-depth class profiles); "
                "median MaxFuse match score and fraction of protein cells matched. Re-runs reproduce kappa_7_lineage within +-0.04; match score vs kappa Spearman rho = 0.98, n = 9."),
    ("Sheet 'WTx prostate per marker'", "Whole-transcriptome prostate sections (A2/A3, CosMx WTx RNA and 64-plex protein on the same section), 62 markers x 2 slides (124 rows)."),
    ("rho_matched_cell", "Per-cell Spearman rho between protein and RNA of the spatially matched RNA cell (<= 3 um)."),
    ("rho_neighbour_8_20um", "Same, with an RNA cell 8-20 um away (negative control)."),
    ("rho_within_type_median", "Median over cell types of the per-cell rho within type."),
    ("rho_celltype_matched", "Cell-type-level rho: protein and RNA averaged per RNA cell type (n_types, 10 curated types), protein cells labelled through matched RNA."),
    ("rho_celltype_unmatched_celesta", "Same with protein cells annotated directly from protein (CELESTA), over n_types_unmatched shared types."),
    ("rna_detect_frac, detected_ge_10pct", "Fraction of RNA cells with >= 1 count; threshold used in Figure S6G. Per gene (rho and detection averaged over the two slides): "
                                           "median rho 0.53 vs 0.29, n = 6 vs 55 genes, Mann-Whitney P = 0.18. Per marker x slide (each marker counted twice, not independent): "
                                           "0.60 vs 0.28, n = 12 vs 112, P = 0.055."),
    ("Sources", "Analysis outputs of the RNA-protein matching (code repository: H_maxfuse results and pseudobulk tables; E_pros_depth per-marker tables)."),
]
write("TableS5.xlsx", {"Atlas per marker x organ": b, "Atlas per organ": osum, "WTx prostate per marker": dt}, s5_readme)

# =====================================================================  Table S6: panel gene lists (vendor lists, copied unchanged)
p6 = pd.read_excel(NAT / "Table_3_v2.xlsx", sheet_name=None)
names = {"Xenium_Human_Multi_v1": "Xenium Multi-tissue 377", "CosMx_Human_1K": "CosMx 1K (UCC)", "CosMx_Human_6K": "CosMx 6K Discovery",
         "CosMx_WTx_Draft": "CosMx WTx", "Xenium_Human_Prime_5K": "Xenium Prime 5K", "CosMx_Human_Protein_IO": "CosMx protein IO 64"}
p6 = {names[k]: v for k, v in p6.items()}
s6_readme = [("Scope", "Panel target lists (human panels) as supplied by the vendors."),
             *[(s, f"{len(d)} rows; columns: {', '.join(map(str, d.columns))}") for s, d in p6.items()],
             ("CosMx WTx note", "Sheet is the vendor draft list; the released prostate WTx objects hold 18,934 genes."),
             ("Row counts", "The CosMx RNA lists include negative-control probe rows (CosMx 1K: 1,011 rows for 1,000 probes). The Xenium Prime 5K sheet has 5,006 rows "
                            "against the nominal 5,001 genes; the difference is not reconciled here."),
             ("CosMx protein note", "Includes segmentation/control rows from the vendor list; the analysed IO panel has 64 targets.")]
write("TableS6.xlsx", p6, s6_readme)
print("discordant in both cohorts:", both)
print("core x platform > half:", caution)

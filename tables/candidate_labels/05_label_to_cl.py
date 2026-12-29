"""label_to_CL.csv: every release cell-type label (all organs, all label columns) and every new candidate label -> Cell Ontology.

Release labels: ordered regex rules -> CL term name; names resolved to CL ids with the EBI OLS4 API (exact label match,
cached in outputs/cl_name_cache.json). New labels: CL ids come with the Tabula Sapiens reference (CELLxGENE curation).
mapping_level: exact = label names the CL term; parent = label is a cluster ID / subtype without its own CL term and is
mapped to the closest parent; none = no defensible CL term (mixed, unknown, tumour clusters handled as 'malignant cell').
Run locally: python 05_label_to_cl.py (reads A_verify/t13x_release_celltype_counts.csv and M_reannot refs).
"""
import json, os, re, urllib.parse, urllib.request
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(os.path.dirname(HERE), "outputs")

# (regex on label, CL term name, mapping_level, lineage)
RULES = [
    (r"^(Unknown|MixedT|immune_epithelial|Immune_Epithelial|Lymphoid-Other|Other-LN\d+|mixed.*|nan|none|Unresolved)$", None, "none", "Unresolved"),
    (r"Tumor|CCL21\+TP53\+", "malignant cell", "parent", "Epithelial"),
    (r"^IgA.plasma", "IgA plasma cell", "exact", "Plasma"), (r"^IgG.plasma", "IgG plasma cell", "exact", "Plasma"),
    (r"^IgM.plasma", "IgM plasma cell", "exact", "Plasma"),
    (r"plasmablast|Plasmablast", "plasmablast", "exact", "Plasma"),
    (r"^(Plasma|Lymphoid-Plasma|Antibody.secreting.B.cells|Cycling.plasma.cell)$", "plasma cell", "exact", "Plasma"),
    (r"plasma-|Plasma-LN|B.Plasma-LN", "plasma cell", "parent", "Plasma"),
    (r"^(GC B|GC.B.cell)$", "germinal center B cell", "exact", "B"), (r"^DZ.GC", "germinal center B cell", "parent", "B"),
    (r"^LZ.GC", "germinal center B cell", "parent", "B"),
    (r"FCRL4\+.Memory.B|^Memory.B$|^Memory B$", "memory B cell", "exact", "B"),
    (r"^(Naive B|Naive.B|STAT1\+.Naive.B|B.Naive-LN\d+)$", "naive B cell", "exact", "B"),
    (r"^Naive/Memory B$", "B cell", "parent", "B"),
    (r"^Pre.B$", "precursor B cell", "exact", "B"), (r"^Pro.B$", "pro-B cell", "exact", "B"),
    (r"^Immature.B$", "immature B cell", "exact", "B"),
    (r"^(B|B.cell|Bcell|bcell|Lymphoid-B|Mature.B.cells|Cycling B|Cycling.B.cell)$", "B cell", "exact", "B"),
    (r"^B-LN\d+|^B.Other|^B.Activated", "B cell", "parent", "B"),
    (r"^(T follicular helper|Tfh)$", "T follicular helper cell", "exact", "T/NK"),
    (r"^(Treg|T.cell.regulatory)$", "regulatory T cell", "exact", "T/NK"),
    (r"^Th1$", "T-helper 1 cell", "exact", "T/NK"), (r"^Th17$", "T-helper 17 cell", "exact", "T/NK"),
    (r"^MAIT", "mucosal-associated invariant T cell", "exact", "T/NK"),
    (r"gdT|gamma.delta|Gamma delta", "gamma-delta T cell", "exact", "T/NK"),
    (r"^(NK T|NK.T.cell)$", "mature NK T cell", "exact", "T/NK"),
    (r"^(NK|NK cell|NK.cell|nk|NK.like.cells)$", "natural killer cell", "exact", "T/NK"), (r"^NK-LN", "natural killer cell", "parent", "T/NK"),
    (r"^ILC2$", "group 2 innate lymphoid cell", "exact", "T/NK"), (r"ILC3", "group 3 innate lymphoid cell", "exact", "T/NK"),
    (r"^(ILC T|ILCP)$", "innate lymphoid cell", "parent", "T/NK"),
    (r"^CLP$", "common lymphoid progenitor", "exact", "HSPC"),
    (r"^Activated CD4 T$", "activated CD4-positive, alpha-beta T cell", "exact", "T/NK"),
    (r"^Activated CD8 T$", "activated CD8-positive, alpha-beta T cell", "exact", "T/NK"),
    (r"^(NaiveCD4|T_CD4_naive|SELL\+.CD4.T|SELL\+ CD4 T)$", "naive thymus-derived CD4-positive, alpha-beta T cell", "exact", "T/NK"),
    (r"^(NaiveCD8|T_CD8_naive|SELL\+.CD8.T)$", "naive thymus-derived CD8-positive, alpha-beta T cell", "exact", "T/NK"),
    (r"^(CD8 Tmem|CD8.Tmem|T_CD8_memory|CX3CR1\+.CD8.Tmem)$", "CD8-positive, alpha-beta memory T cell", "exact", "T/NK"),
    (r"^T_CD4_memory$", "CD4-positive, alpha-beta memory T cell", "exact", "T/NK"),
    (r"^Resident memory T$", "memory T cell", "parent", "T/NK"),
    (r"^IEL T$", "intraepithelial lymphocyte", "exact", "T/NK"),
    (r"CytotoxicCD8|CD8\+ Effector", "effector CD8-positive, alpha-beta T cell", "exact", "T/NK"),
    (r"CD4\+ Effector", "effector CD4-positive, alpha-beta T cell", "exact", "T/NK"),
    (r"^(CD4\+ T|T.cell.CD4|cd4_tcell)$", "CD4-positive, alpha-beta T cell", "exact", "T/NK"),
    (r"^(CD8\+ T|T.cell.CD8|cd8_tcell)$", "CD8-positive, alpha-beta T cell", "exact", "T/NK"),
    (r"^CD3..alpha.beta.T.cells$", "alpha-beta T cell", "exact", "T/NK"),
    (r"^(Lymphoid-T|Tcells|tcell|T/NK|Naive/Memory T|Cycling T|Activated.T|T-LN\d+)$", "T cell", "parent", "T/NK"),
    (r"^(T reticular|T.reticular)$", "fibroblastic reticular cell", "parent", "Stromal"),
    (r"FibroblasticReticular", "fibroblastic reticular cell", "exact", "Stromal"),
    (r"^FDC$", "follicular dendritic cell", "exact", "Stromal"),
    (r"^(pDC|Plasmacytoid.dendritic.cell)$", "plasmacytoid dendritic cell", "exact", "Myeloid"),
    (r"^cDC1$", "CD141-positive myeloid dendritic cell", "exact", "Myeloid"),
    (r"^cDC2$", "CD1c-positive myeloid dendritic cell", "exact", "Myeloid"),
    (r"^(cDC|mDC)$", "conventional dendritic cell", "exact", "Myeloid"),
    (r"^(moDC|moDC-LN\d+)$", "monocyte-derived dendritic cell", "exact", "Myeloid"),
    (r"^(DC|Dendritic.cell|dendritic|Lymphoid-DC|Lymphoid.DC|DC-LN\d+)$", "dendritic cell", "parent", "Myeloid"),
    (r"^MDSC$", "myeloid suppressor cell", "exact", "Myeloid"),
    (r"MPO\+.mono.neutrophil|^(Neutrophil|neutrophil)$", "neutrophil", "exact", "Granulocyte"),
    (r"Inflammatory.macrophage|MMP9\+.Inflammatory", "macrophage", "parent", "Myeloid"),
    (r"^(Monocyte|Monocytes|monocyte|Monocyte-LN\d+)$", "monocyte", "exact", "Myeloid"),
    (r"acrophage|macrophage_monocyte", "macrophage", "exact", "Myeloid"),
    (r"^(Myeloid|immune|immune-.*|mixedimmune-pancreas)$", "leukocyte", "parent", "Unresolved"),
    (r"[Mm]ast", "mast cell", "exact", "Mast"),
    (r"^(RBC)$", "erythrocyte", "exact", "Erythroid"), (r"^(Erythroid|Erthyroid.cells)$", "erythroid lineage cell", "exact", "Erythroid"),
    (r"^Megakaryocyte$", "megakaryocyte", "exact", "Megakaryocyte"),
    (r"Central.venous.LSEC|Periportal.LSEC", "endothelial cell of hepatic sinusoid", "exact", "Endothelial"),
    (r"^LEC", "endothelial cell of lymphatic vessel", "exact", "Endothelial"),
    (r"arterial capillary|arterial.capillary|venous.capillary", "capillary endothelial cell", "exact", "Endothelial"),
    (r"arterial.EC|arterial EC", "endothelial cell of artery", "exact", "Endothelial"),
    (r"venous.EC|venous EC|Portal.endothelial", "vein endothelial cell", "exact", "Endothelial"),
    (r"^(Endothelial|endothelial|endothelial-appendix|cycling.EC|Endothelial-LN\d+)$", "endothelial cell", "exact", "Endothelial"),
    (r"Stellate", "hepatic stellate cell", "exact", "Stromal"),
    (r"pericyte|Pericyte", "pericyte", "exact", "Stromal"),
    (r"vascular_smooth_muscle", "vascular associated smooth muscle cell", "exact", "Stromal"),
    (r"Smooth_Muscle", "smooth muscle cell", "exact", "Stromal"),
    (r"[Mm]yofibroblast", "myofibroblast cell", "exact", "Stromal"),
    (r"^ICC$", "interstitial cell of Cajal", "exact", "Stromal"),
    (r"^Mesothelium$", "mesothelial cell", "exact", "Stromal"),
    (r"^adipose$", "adipocyte", "exact", "Stromal"),
    (r"fibroblast|Fibroblast", "fibroblast", "exact", "Stromal"),
    (r"^(Stromal \d|Transitional Stromal|Stromal-LN|stroma|Mesenchymal-Stromal|mLN Stroma|mLTo|cycling.stromal)", "stromal cell", "parent", "Stromal"),
    (r"^(Mesenchymal|Mesenchymal.cell|Developmental mesenchymal)$", "mesenchymal cell", "exact", "Stromal"),
    (r"^(Neuron|cycling.neuroblast)$", "neuron", "exact", "Glia/Neural"),
    (r"Glia|glia|Clu\+S100B\+", "glial cell", "exact", "Glia/Neural"), (r"^Neuronal-Glial$", "neural cell", "parent", "Glia/Neural"),
    (r"^Hep\.\d", "hepatocyte", "parent", "Hepatocyte"), (r"^Cholangiocytes$", "cholangiocyte", "exact", "Epithelial"),
    (r"^Pancreatic.A.cell$", "pancreatic A cell", "exact", "Endocrine"), (r"^Pancreatic.D.cell$", "pancreatic D cell", "exact", "Endocrine"),
    (r"^Type.B.pancreatic.cell$", "type B pancreatic cell", "exact", "Endocrine"),
    (r"^acinar-pancreas$", "pancreatic acinar cell", "exact", "Epithelial"), (r"^ductal-pancreas$", "pancreatic ductal cell", "exact", "Epithelial"),
    (r"^L cells", "type L enteroendocrine cell", "exact", "Endocrine"), (r"EEC|Enteroendocrine", "enteroendocrine cell", "exact", "Endocrine"),
    (r"BEST4", "BEST4+ enterocyte", "exact", "Epithelial"),
    (r"Goblet|goblet", "goblet cell", "exact", "Epithelial"), (r"^Paneth$", "paneth cell", "exact", "Epithelial"),
    (r"^Tuft$", "tuft cell", "exact", "Epithelial"), (r"Microfold", "M cell of gut", "exact", "Epithelial"),
    (r"^Colonocyte$", "colonocyte", "exact", "Epithelial"), (r"^(Enterocyte|Absorptive epithelial)$", "enterocyte", "exact", "Epithelial"),
    (r"^(Stem|Stem cell|Stem cells|Stem.cells|stem-appendix)$", "intestinal crypt stem cell", "exact", "Epithelial"),
    (r"^(TA|Transient amplifying)$", "transit amplifying cell", "exact", "Epithelial"),
    (r"^Distal.progenitor$", "epithelial cell", "parent", "Epithelial"),
    (r"Crypt|CLDN10\+", "epithelial cell", "parent", "Epithelial"),
    (r"^(Epithelial|epithelial)$", "epithelial cell", "exact", "Epithelial"),
    (r"^epithelial2?-", "epithelial cell", "parent", "Epithelial"),
]


LIN_NAME = {"Epithelial": "epithelial cell", "Hepatocyte": "hepatocyte", "Endocrine": "endocrine cell", "Endothelial": "endothelial cell",
            "Stromal": "stromal cell", "T/NK": "T cell|natural killer cell", "B": "B cell", "Plasma": "plasma cell",
            "Myeloid": "myeloid leukocyte", "Mast": "mast cell", "Granulocyte": "granulocyte", "Erythroid": "erythroid lineage cell",
            "Megakaryocyte": "megakaryocyte", "HSPC": "hematopoietic precursor cell", "Glia/Neural": "neural cell", "Unresolved": ""}


def ols_id(name, cache):
    if name in cache:
        return cache[name]
    q = urllib.parse.urlencode({"q": name, "ontology": "cl", "exact": "true", "queryFields": "label", "rows": 5})
    with urllib.request.urlopen(f"https://www.ebi.ac.uk/ols4/api/search?{q}", timeout=30) as r:
        docs = json.load(r)["response"]["docs"]
    hit = [d for d in docs if d.get("obo_id", "").startswith("CL:") and d["label"].lower() == name.lower()]
    cache[name] = hit[0]["obo_id"] if hit else None
    return cache[name]


def map_label(lab):
    for pat, name, level, lin in RULES:
        if re.search(pat, lab):
            return name, level, lin
    return None, "unmapped", "Unresolved"


if __name__ == "__main__":
    cpath = os.path.join(OUT, "cl_name_cache.json")
    cache = json.load(open(cpath)) if os.path.exists(cpath) else {}
    c = pd.read_csv(os.path.join(AN, "A_verify/t13x_release_celltype_counts.csv"))
    c = c[~c.column.str.endswith(("_source", "_confidence"))]
    c["organ_record"] = c.record.str.replace("saha-v1-", "", regex=False)
    rel = (c.groupby("label").agg(cells=("n", "sum"), label_columns=("column", lambda x: ";".join(sorted(set(x)))),
                                  records=("organ_record", lambda x: ";".join(sorted(set(x))))).reset_index())
    rel[["CL_name", "mapping_level", "lineage"]] = rel.label.apply(lambda l: pd.Series(map_label(str(l))))
    rel.insert(0, "label_set", "release v1")
    # new candidate labels (Tabula Sapiens reference types actually used) + lineage vocabulary
    from annot_lib import LINEAGE_CL, ts_lineage   # noqa: E402  (annot_lib imports zarr/anndata; local env has both)
    ref = pd.read_csv(os.path.join(OUT, "ref_types_used.csv"))   # reference types actually used (after DROP/BORROW)
    new = (ref.groupby(["cell_type", "CL"]).agg(records=("ref", lambda x: ";".join(sorted(set(x))))).reset_index()
           .rename(columns={"cell_type": "label", "CL": "CL_id"}))
    new["CL_name"] = new.label
    new["mapping_level"] = "exact (CELLxGENE curated)"
    new["lineage"] = new.label.map(ts_lineage)
    new.insert(0, "label_set", "M_reannot fine (Tabula Sapiens)")
    lin = pd.DataFrame([{"label_set": "M_reannot broad lineage", "label": k, "CL_id": v, "CL_name": LIN_NAME.get(k),
                         "mapping_level": "exact" if v and "|" not in v else ("union of two CL terms" if v else "none"),
                         "lineage": k} for k, v in LINEAGE_CL.items()])
    names = sorted(set(rel.CL_name.dropna()) | {v for k, v in LIN_NAME.items() if v and "|" not in v})
    for nme in names:
        ols_id(nme, cache)
    for k, v in LIN_NAME.items():   # lineage CL ids in annot_lib must match OLS
        if v and "|" not in v:
            assert cache.get(v) == LINEAGE_CL[k], (k, v, cache.get(v), LINEAGE_CL[k])
    json.dump(cache, open(cpath, "w"), indent=1)
    rel["CL_id"] = rel.CL_name.map(lambda x: cache.get(x) if x else None)
    miss = rel[rel.CL_name.notna() & rel.CL_id.isna()].CL_name.unique()
    print("CL names not resolved by OLS:", list(miss))
    out = pd.concat([rel, new, lin], ignore_index=True)[["label_set", "label", "CL_id", "CL_name", "mapping_level", "lineage", "cells", "label_columns", "records"]]
    out.to_csv(os.path.join(OUT, "label_to_CL.csv"), index=False)
    print(out.groupby(["label_set", "mapping_level"]).size().to_string())
    print("unmapped:", rel[rel.mapping_level == "unmapped"].label.tolist())

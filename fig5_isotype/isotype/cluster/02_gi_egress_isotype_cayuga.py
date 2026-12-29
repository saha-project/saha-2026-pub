"""Cayuga job: per-unit egress-score variants + plasma-restricted isotype metrics.

Re-implements Across-GI/scripts/69_plasma_egress_colocalization.py and 75_panel_C_spatial_isotype.py on the
organ-wise atlas objects (202502_SAHA_Integration/00_OrganWise_RNA_annData/adata_{ORG}.h5ad, read-only),
because the *_RNA_cleaned.h5ad inputs those scripts used are Dropbox online-only placeholders locally.
Unit = SAHA_Sample x SAHA_batchcode (original used batch_id); coords = CenterX/Y_global_px.

Writes to OUT (argv[1]):
  egress_per_unit_niche.csv     long: unit x niche x cell-mask x score-variant
  isotype_per_unit_niche.csv    pure-IgG metrics per unit x niche x cell-mask
  pc_isotype_per_unit.csv       LN + APE (+ILE/COL) whole-section plasma-cell isotype metrics
  label_tables.csv              Insitutype_Labelled counts per organ (audit of PC label choice)
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
from sklearn.neighbors import NearestNeighbors

SRC = Path(f"{SAHA_DATA_DIR}/atlas_integration/00_OrganWise_RNA_annData")
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
ISO = ["IGHA1", "IGHG1", "IGHG2", "IGHM", "IGHD"]
NICHE_GENES = ["CCL19", "CCL21", "CXCL13"]
NICHES = ["LP-distal", "GALT-edge", "GALT-interior"]
# score variants: (+genes, -genes). S1PR1 / S1PR2 are not on the CosMx 1K panel (checked below).
VARIANTS = {
    "original": (["CXCR4"], ["CXCR5", "GPR183"]),
    "LOO_noCXCR4": ([], ["CXCR5", "GPR183"]),
    "LOO_noCXCR5": (["CXCR4"], ["GPR183"]),
    "LOO_noGPR183": (["CXCR4"], ["CXCR5"]),
    "extended": (["CXCR4", "S1PR1", "KLF2", "SELL", "CCR7"], ["CXCR5", "GPR183", "S1PR2"]),
    "extended_noSELL_CCR7": (["CXCR4", "S1PR1", "KLF2"], ["CXCR5", "GPR183", "S1PR2"]),
    "CXCR4_only": (["CXCR4"], []),
    "KLF2_only": (["KLF2"], []),
}
GENES = sorted(set(ISO + NICHE_GENES + sum([p + m for p, m in VARIANTS.values()], []) + ["JCHAIN", "MZB1", "IGKC"]))


def z(x):
    s = x.std()
    return (x - x.mean()) / s if s > 0 else np.zeros_like(x)


def pc_label_mask(lab):
    s = pd.Series(lab)
    return (s.str.contains("plasma", case=False) & ~s.str.contains("plasmacytoid", case=False)).to_numpy()


def run_organ(org, eg_rows, iso_rows, pc_rows, lab_rows):
    a = ad.read_h5ad(SRC / f"adata_{org}.h5ad", backed="r")
    present = [g for g in GENES if g in a.var_names]
    missing = [g for g in GENES if g not in a.var_names]
    print(org, a.shape, "missing:", missing, flush=True)
    a = a[:, present].to_memory()
    norm = a.layers["normalized"]; raw = a.layers["raw"]
    norm = norm.toarray() if sp.issparse(norm) else np.asarray(norm)
    raw = raw.toarray() if sp.issparse(raw) else np.asarray(raw)
    N = pd.DataFrame(norm, columns=present); Rw = pd.DataFrame(raw, columns=present)
    # library size from the full object is not loaded; use nCount_RNA
    lib = a.obs["nCount_RNA"].to_numpy(float)
    lab = a.obs["Insitutype_Labelled"].astype(str).to_numpy()
    for l, n in pd.Series(lab).value_counts().items():
        lab_rows.append(dict(organ=org, label=l, n=int(n)))
    pc_lab = pc_label_mask(lab)
    ig = Rw[[g for g in ISO + ["IGKC", "JCHAIN"] if g in present]].sum(1).to_numpy()
    pc_mk = (ig >= 10) & (ig / np.maximum(lib, 1) >= 0.3)
    igh = (Rw[ISO] > 0).any(axis=1).to_numpy()
    samples = a.obs["SAHA_Sample"].astype(str).to_numpy()
    batches = a.obs["SAHA_batchcode"].astype(str).to_numpy()
    x = a.obs["CenterX_global_px"].to_numpy(float); y = a.obs["CenterY_global_px"].to_numpy(float)

    for s in sorted(set(samples)):
        for b in sorted(set(batches)):
            m = np.where((samples == s) & (batches == b))[0]
            if len(m) < 2000:
                continue
            coords = np.column_stack([x[m], y[m]])
            ok = np.isfinite(coords).all(1)
            m, coords = m[ok], coords[ok]
            unit = f"{s}__{b}"
            # whole-unit plasma-cell isotype metrics (all organs)
            for mname, mm in [("PC_label", pc_lab[m]), ("PC_marker", pc_mk[m])]:
                sub = Rw.iloc[m[mm]][ISO]
                pos = sub.sum(1) > 0
                dom = sub[pos].idxmax(1)
                pc_rows.append(dict(organ=org, sample=s, batch=b, unit_id=unit, mask=mname, n=int(mm.sum()),
                                    median_lib=float(np.median(lib[m[mm]])) if mm.sum() else np.nan,
                                    **{f"pos_{g}": float((sub[g] > 0).mean()) if len(sub) else np.nan for g in ISO},
                                    **{f"dom_{g}": float((dom == g).mean()) if pos.sum() else np.nan for g in ISO}))
            if org == "LN" or len(m) < 500:
                continue
            chemo = N.iloc[m][[g for g in NICHE_GENES if g in present]].sum(1).to_numpy()
            nn = NearestNeighbors(n_neighbors=21).fit(coords)
            _, idx = nn.kneighbors(coords)
            cs = chemo[idx[:, 1:]].mean(1)
            q6, q9 = np.quantile(cs, [0.6, 0.9])
            niche = np.where(cs >= q9, "GALT-interior", np.where(cs >= q6, "GALT-edge", "LP-distal"))
            if igh[m].sum() < 30:
                continue
            zs = {g: z(N.iloc[m][g].to_numpy()) for g in present}  # z across all cells in unit, as original
            scores = {v: sum([zs[g] for g in p if g in zs], np.zeros(len(m))) - sum([zs[g] for g in q if g in zs], np.zeros(len(m)))
                      for v, (p, q) in VARIANTS.items()}
            masks = {"IGHpos(original)": igh[m], "IGHpos_PC_label": igh[m] & pc_lab[m],
                     "IGHpos_nonPC": igh[m] & ~pc_lab[m], "PC_marker": pc_mk[m]}
            for nich in NICHES:
                inn = niche == nich
                for mk, mv in masks.items():
                    sel = inn & mv
                    row = dict(organ=org, sample=s, batch=b, unit_id=unit, niche=nich, mask=mk, n=int(sel.sum()),
                               frac_PC_label_among_IGHpos=float(pc_lab[m][inn & igh[m]].mean()) if (inn & igh[m]).any() else np.nan)
                    for v, sc in scores.items():
                        row[v] = float(sc[sel].mean()) if sel.sum() >= 10 else np.nan
                    eg_rows.append(row)
                # pure-IgG (original definition: among IGHA1/IGHG1/IGHG2+ cells)
                gpos = (Rw.iloc[m][["IGHG1", "IGHG2"]] > 0).any(axis=1).to_numpy()
                apos = (Rw.iloc[m]["IGHA1"] > 0).to_numpy()
                for mk, mv in [("all_cells(original)", np.ones(len(m), bool)), ("PC_label", pc_lab[m]),
                               ("PC_marker", pc_mk[m]), ("nonPC", ~pc_lab[m])]:
                    sel = inn & mv & (gpos | apos)
                    if sel.sum() < 10:
                        continue
                    sub = Rw.iloc[m[sel]][ISO]
                    iso_rows.append(dict(organ=org, sample=s, batch=b, unit_id=unit, niche=nich, mask=mk,
                                         n_IgG_or_IgA_pos=int(sel.sum()),
                                         frac_pure_igg=float((gpos[sel] & ~apos[sel]).mean()),
                                         frac_pure_iga=float((apos[sel] & ~gpos[sel]).mean()),
                                         frac_dom_IgG=float(sub[["IGHG1", "IGHG2"]].max(1).gt(sub["IGHA1"]).mean())))
            print("  ", unit, len(m), flush=True)


eg, iso, pcr, labr = [], [], [], []
for org in ["APE", "ILE", "COL", "LN"]:
    run_organ(org, eg, iso, pcr, labr)
pd.DataFrame(eg).to_csv(OUT / "egress_per_unit_niche.csv", index=False)
pd.DataFrame(iso).to_csv(OUT / "isotype_per_unit_niche.csv", index=False)
pd.DataFrame(pcr).to_csv(OUT / "pc_isotype_per_unit.csv", index=False)
pd.DataFrame(labr).to_csv(OUT / "label_tables.csv", index=False)
print("done")

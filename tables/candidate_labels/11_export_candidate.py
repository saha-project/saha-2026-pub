"""Release add-on: supplementary candidate cell-type columns for LN, PANC, LIV and BM (adopted 2026-11-23).

Two steps:
  Cayuga:  python 11_export_candidate.py ids   -> outputs/release_ids/<sid>.parquet (cell ids, in order, from the release
           object's obs; same rule as 02_annotate: obs['cell'] if present else the obs index)
  local:   python 11_export_candidate.py       -> outputs/release_addon/<sid>_cell_type_candidate.parquet (+ README.md,
           label_to_CL.csv, acq_label_quality.csv); asserts row counts and ids against release_ids/ and against
           acquisition_cells in tables/release_manifest/release_manifest.csv.

Columns: cell, cell_type_candidate (fine call), cell_type_candidate_broad, cell_type_candidate_CL (CL id of the fine call),
cell_type_candidate_confidence (high/medium/low), cell_type_candidate_hc (broad call only where confidence == high and, for
acquisitions in HC_ALLOW, only for the lineages listed there).
'Unresolved' calls are written as null.

Requires the 2026-11-23 rerun of 02_annotate (annot_lib.TS_LINEAGE fixed: mast cell -> Mast, pancreatic A cell -> Endocrine);
the assert below fails if any reference type still maps to lineage 'Unresolved'.
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import os, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
O = os.path.join(os.path.dirname(HERE), "outputs")
ACQ = {"SAHA_CR_LN_A1_EC03": "saha-v1-lymph-node", "SAHA_CR_PANC_A1_EC02": "saha-v1-pancreas-cosmx",
       "SAHA_CR_PANC_A1_SJ01": "saha-v1-pancreas-cosmx", "SAHA_CR_LIV_A1_TAP01": "saha-v1-liver",
       "SAHA_CR_LIV_A1_TAP02": "saha-v1-liver", "SAHA_CR_LIV_A2_TAP01": "saha-v1-liver", "SAHA_CR_LIV_A2_TAP02": "saha-v1-liver",
       "SAHA_CR_BM_I17_TAP03": "saha-v1-bone-marrow", "SAHA_CR_BM_I18_TAP03": "saha-v1-bone-marrow",
       "SAHA_CR_BM_I194082_TAP02": "saha-v1-bone-marrow", "SAHA_CR_BM_I195889_TAP02": "saha-v1-bone-marrow"}
# hc column restricted to lineages with independent (serial-protein) support; other acquisitions: any lineage (user decision 2026-11-23)
HC_ALLOW = {"SAHA_CR_LN_A1_EC03": {"B", "T/NK", "Plasma"}}
MANIFEST = os.path.join(os.environ.get("SAHA_DATA_DIR", "data"), "manuscript/tables/"
                              "release_manifest/release_manifest.csv")


def release_ids():
    import zarr
    from anndata.io import read_elem
    R = f"{SAHA_DATA_DIR}/release_v1"
    os.makedirs(f"{O}/release_ids", exist_ok=True)
    for sid, rec in ACQ.items():
        g = zarr.open(f"{R}/{rec}/{sid}.zarr/tables/table/obs", mode="r")
        key = "cell" if "cell" in g else g.attrs["_index"]
        ids = pd.Series(read_elem(g[key])).astype(str)
        pd.DataFrame({"cell": ids.values}).to_parquet(f"{O}/release_ids/{sid}.parquet", index=False)
        print(sid, key, len(ids), flush=True)


def export_one(sid):
    d = pd.read_parquet(f"{O}/cells_{sid}.parquet", columns=["cell", "label_fine", "label_fine_call", "label_broad",
                                                             "label_broad_call", "CL_fine", "confidence"])
    assert not (d.label_broad == "Unresolved").any(), f"{sid}: a reference type has no lineage"
    broad, fine = d.label_broad_call, d.label_fine_call
    out = pd.DataFrame({
        "cell": d.cell.astype(str),
        "cell_type_candidate": fine.where(fine != "Unresolved"),
        "cell_type_candidate_broad": broad.where(broad != "Unresolved"),
        "cell_type_candidate_CL": d.CL_fine.where(fine != "Unresolved"),
        "cell_type_candidate_confidence": d.confidence,
    })
    high = d.confidence == "high"
    # every high-confidence cell must carry a broad call (fails if another lineage-map gap like the alpha one appears)
    assert out.cell_type_candidate_broad[high].notna().all(), sid
    keep = high & out.cell_type_candidate_broad.isin(HC_ALLOW[sid]) if sid in HC_ALLOW else high
    out["cell_type_candidate_hc"] = out.cell_type_candidate_broad.where(keep)
    assert out.cell_type_candidate_hc.notna().sum() == keep.sum(), sid
    if sid in HC_ALLOW:
        assert set(out.cell_type_candidate_hc.dropna().unique()) <= HC_ALLOW[sid], sid
    return out


def main():
    A = f"{O}/release_addon"
    os.makedirs(A, exist_ok=True)
    man = pd.read_csv(MANIFEST).drop_duplicates("sample_id").set_index("sample_id").acquisition_cells
    rows = []
    for sid in ACQ:
        out = export_one(sid)
        rel = pd.read_parquet(f"{O}/release_ids/{sid}.parquet").cell.astype(str)
        assert len(out) == len(rel) == int(man[sid]), (sid, len(out), len(rel), man[sid])
        assert out.cell.is_unique and (out.cell.values == rel.values).all(), f"{sid}: cell ids differ from release"
        out.to_parquet(f"{A}/{sid}_cell_type_candidate.parquet", index=False)
        rows.append({"sample_id": sid, "cells": len(out), "ids_match_release": True,
                     "high": int((out.cell_type_candidate_confidence == "high").sum()),
                     "hc_labelled": int(out.cell_type_candidate_hc.notna().sum())})
    s = pd.DataFrame(rows)
    print(s.to_string(index=False))
    s.to_csv(f"{A}/export_check.csv", index=False)
    pd.read_csv(f"{O}/label_to_CL.csv").to_csv(f"{A}/label_to_CL.csv", index=False)
    pd.read_csv(f"{O}/acq_label_quality.csv").to_csv(f"{A}/acq_label_quality.csv", index=False)


if __name__ == "__main__":
    release_ids() if sys.argv[1:] == ["ids"] else main()

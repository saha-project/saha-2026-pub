"""Benchmark cell table + splits for the v2-preview depth tier (2026-11-20).
Joins existing E_pros_depth outputs (read-only): curated labels (a1/ref_types), slide/core/fov (a1/cell_labels),
transcripts per cell (a1/transcripts_per_cell) and RNA<->protein position matches at 3 um (a3/*_matched_pairs_3um).
Splits: patient-disjoint by slide (patients on A2 and A3 are distinct): fold "A2->A3" trains on A2, tests on A3; and reverse.
A per-patient (7-fold) split can replace this once the core->patient map is available.
Outputs: out/cells.parquet, out/splits.json, out/cells_summary.csv
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import json, pandas as pd
E = f"{SAHA_DATA_DIR}/analysis/E_pros_depth/out"
O = f"{SAHA_DATA_DIR}/analysis/I_depth_benchmark/out"
lab = pd.read_parquet(f"{E}/a1/cell_labels.parquet", columns=["slide", "fov", "Core_ID", "insitutype"])
ref = pd.read_parquet(f"{E}/a1/ref_types.parquet")
tx = pd.read_parquet(f"{E}/a1/transcripts_per_cell.parquet", columns=["tx_19k", "genes_19k", "tx_1k", "area_um2"])
assert lab.index.equals(ref.index) and lab.index.equals(tx.index), "cell index mismatch between a1 tables"
c = lab.join(ref).join(tx)
cc = pd.concat([pd.read_parquet(f"{E}/a2/{sl}_cosmx_cells_core.parquet", columns=["x_um", "y_um", "core"]) for sl in ["A2", "A3"]])
assert cc.index.is_unique and c.index.isin(cc.index).all(), "core table does not cover every cell"
c = c.join(cc)
c["core_id"] = c.slide.astype(str) + "_" + c.core.astype(str)  # A2: Core_ID-derived, A3: geometric gcNN (= release PROS_A3_geoNN)
c.index.name = "rna_cell"
pairs = []
for sl in ["A2", "A3"]:
    p = pd.read_parquet(f"{E}/a3/{sl}_matched_pairs_3um.parquet").assign(slide_pairs=sl)
    pairs.append(p)
P = pd.concat(pairs).drop_duplicates("rna_cell").set_index("rna_cell")
miss = (~P.index.isin(c.index)).sum()
print("pairs:", len(P), "| pair rna_cell ids not in label table:", miss)
c = c.join(P[["prt_index", "dist_um"]], how="left")
c["has_protein_match"] = c.prt_index.notna()
c["slide"] = c.slide.astype(str)
c.to_parquet(f"{O}/cells.parquet")
slides = sorted(c.slide.unique()); print("slides:", slides)
splits = {f"{a}->{b}": {"train_slide": a, "test_slide": b} for a in slides for b in slides if a != b}
json.dump({"unit": "slide (patient-disjoint)", "folds": splits,
           "notes": "Unresolved cells (ref_type == Unresolved) excluded from cell-type metrics, kept for expression tasks."},
          open(f"{O}/splits.json", "w"), indent=2)
s = c.groupby("slide").agg(cells=("fov", "size"), cores=("core_id", "nunique"), matched=("has_protein_match", "sum"),
                           unresolved=("ref_type", lambda v: (v == "Unresolved").mean()), median_tx=("tx_19k", "median"))
s.to_csv(f"{O}/cells_summary.csv"); print(s.to_string())
print(c.ref_type.value_counts().to_string())
assert len(c) == 386_446

"""Task 7: GC composition per GC and pooled per organ (LN vs APE).
Inputs (read-only): Cross-organ/outputs/gc_obs_assignments.csv (row order = adata.obs order, as used in
scripts/05_figure2_microarchitecture.py) + Data/preprocessed/adata_combined_appendix_lymph_node.h5ad obs only.
Two views: all GCs, and excluding flagged GCs (gc_registry.flagged)."""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import h5py, pandas as pd, anndata as ad
B = f"{SAHA_DATA_DIR}/2025_SAHA/"
OUT = B + "Analysis/Cross-organ/outputs/"
obs = ad.read_h5ad(B + "Data/preprocessed/adata_combined_appendix_lymph_node.h5ad", backed="r").obs
a = pd.read_csv(OUT + "gc_obs_assignments.csv", index_col=0)
assert len(a) == len(obs)
assert (a.index.astype(str) == obs.index.astype(str)).all(), "row order mismatch"
a["ct"] = obs["cell_types_insitutype"].astype(str).values
a["sample"] = obs["SAHA_Sample"].astype(str).values
reg = pd.read_csv(OUT + "gc_registry.csv").set_index("gc_id")
m = a[a.gc_member].copy()
m["organ"] = m.gc_id.str.split("-").str[0]
per_gc = pd.crosstab(m.gc_id, m.ct, margins=True)
print("== counts per GC (gc_member == True)\n", per_gc.to_string())
print("\nsample(s) per organ:", m.groupby("organ")["sample"].unique().to_dict())
for label, sub in [("all GCs", m), ("unflagged GCs", m[~m.gc_id.map(reg.flagged)])]:
    t = pd.crosstab(sub.organ, sub.ct, margins=True)
    print(f"\n== pooled by organ, {label}\n", t.to_string())
    print((t.div(t["All"], axis=0) * 100).round(1).to_string())

# Draft/referee denominator: "four populations" = GCBC + NBC/MBC + FDC + PC (as plotted in the GC-composition panel)
FOUR = ["GCBC", "NBC/MBC", "FDC", "PC"]
f = per_gc.drop(index="All")[FOUR]
f["four_total"] = f.sum(axis=1); f["all_members"] = per_gc.drop(index="All")["All"]
f["PC_pct_of_four"] = (100 * f.PC / f.four_total).round(2)
f["PC_pct_of_all"] = (100 * f.PC / f.all_members).round(2)
print("\n== PC fraction per GC (four-population vs all-member denominator)\n", f.to_string())
assert f.loc["LN-GC4", ["PC", "four_total"]].tolist() == [490, 1400]
assert f.loc["APE-GC2", ["PC", "four_total"]].tolist() == [138, 3870]

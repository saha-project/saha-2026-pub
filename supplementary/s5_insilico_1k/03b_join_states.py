"""K3b (local): join per-state protein separability (K3B, Cayuga) and held-out-gene existence (K3A) with the published
in-silico recovery F1 (E_pros_depth/results/a1/oracle_per_state.csv, res 2). Output: outputs/K3_state_table.csv"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
from pathlib import Path
import re
import pandas as pd
from scipy import stats
K = Path(SAHA_DATA_DIR, "analysis/K_quick"); E = K.parent / "E_pros_depth"
o = pd.read_csv(E / "results/a1/oracle_per_state.csv")
o = o[o.resolution == 2.0].pivot_table(index="label", columns="panel", values="f1")
o["rand1k_mean"] = o[[c for c in o if c.startswith("rand1k")]].mean(1)
p = pd.read_csv(K / "outputs/K3B_state_protein_separability.csv").set_index("state")
h = pd.read_csv(K / "outputs/K3A_curated_state_in_heldout_space.csv", index_col=0)
T = p.join(o[["19K_seed1", "UCC1K", "rand1k_mean"]]).join(h[["best_f1_H1_r2"]])
T = T[~T.type.eq("Unresolved")]
T["protein_supported"] = (T.protein_f1_within_type.fillna(T.protein_f1) - T.protein_f1_within_type_shuffled.fillna(T.protein_f1_shuffled)) >= 0.15
T.to_csv(K / "outputs/K3_state_table.csv")
pd.set_option("display.width", 250)
print(T.round(2).to_string())
print("states", len(T), "recovered at 1K (F1>=0.5):", int((T.UCC1K >= 0.5).sum()), "at 19K seed:", int((T["19K_seed1"] >= 0.5).sum()))
print("protein-supported:", int(T.protein_supported.sum()), "; of those recovered at 1K:", int((T.protein_supported & (T.UCC1K >= 0.5)).sum()),
      "; at 19K:", int((T.protein_supported & (T["19K_seed1"] >= 0.5)).sum()))
print("exist in held-out genes (best F1>=0.5):", int((T.best_f1_H1_r2 >= 0.5).sum()))
print("spearman protein_f1 vs UCC1K f1:", stats.spearmanr(T.protein_f1, T.UCC1K))
print("spearman protein_f1 vs 19K f1:", stats.spearmanr(T.protein_f1, T["19K_seed1"]))

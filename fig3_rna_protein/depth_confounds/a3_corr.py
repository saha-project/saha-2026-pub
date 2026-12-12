"""A3: kappa vs depth across organs, all 9 vs excluding degenerate-label organs (LN, BM, PANC), with instrument generation.
Inputs: H_maxfuse M1 table + rna_obs_extra (same as fig4_v3.kappa_table)."""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import pandas as pd, numpy as np
from scipy.stats import spearmanr, pearsonr
from pathlib import Path
AN = Path(SAHA_DATA_DIR, "analysis"); MF = AN / "H_maxfuse"; OUT = AN / "L_confounds/outputs"
k = pd.read_csv(MF / "results/M1_maxfuse_label_agreement.csv")
t = pd.DataFrame({"k7": k[k.level == "7-lineage"].set_index("organ").kappa, "k4": k[k.level == "4-compartment"].set_index("organ").kappa,
                  "frac_matched": k[k.level == "7-lineage"].set_index("organ").frac_matched})
o = pd.read_parquet(MF / "out/rna_obs_extra.parquet", columns=["SAHA_organcode", "nCount_RNA", "nFeature_RNA", "Panel", "Insitutype_Broad"])
t = t.join(o.groupby("SAHA_organcode")[["nCount_RNA", "nFeature_RNA"]].median())
t["generation"] = o.groupby("SAHA_organcode").Panel.first().map(lambda s: "pre-commercial (1000plx)" if s == "1000plx" else "commercial (UCC 1K)")
t["top_rna_label_frac"] = o.groupby("SAHA_organcode").Insitutype_Broad.agg(lambda s: s.value_counts(normalize=True).iloc[0])
t["degenerate"] = t.index.isin(["LN", "BM", "PANC"])
t.to_csv(OUT / "a3_organ_table.csv")
rows = []
for name, sub in [("all 9", t), ("excl. LN/BM/PANC (n=6)", t[~t.degenerate]), ("commercial only", t[t.generation.str.startswith("comm")]),
                  ("commercial, excl. LN/PANC", t[t.generation.str.startswith("comm") & ~t.degenerate]), ("excl. degenerate + pre-commercial", t[~t.degenerate & t.generation.str.startswith("comm")])]:
    for x in ["nFeature_RNA", "nCount_RNA"]:
        r, p = spearmanr(sub.k7, sub[x]); rows.append(dict(set=name, n=len(sub), x=x, spearman=r, P=p, organs=",".join(sub.index)))
r = pd.DataFrame(rows).drop_duplicates(["set", "x"]); r.to_csv(OUT / "a3_corr.csv", index=False)
print(t.round(3).to_string()); print(r.round(3).to_string())

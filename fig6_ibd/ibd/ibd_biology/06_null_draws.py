"""Saves the 1,000 null draws behind block_agreement_null.csv (set 'all') for plotting (Figure 6E inset).
Re-runs 04_block_agreement.py's null exactly (same pool, same rng seed and draw order) and asserts the summary matches.
Output: block_agreement_null_draws.csv (draw, rho)."""
import os, re
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(f"{HERE}/04_block_agreement.py").read()
i = src.index("# ---- controls for (a)")
j = src.index("out = []")
ns = {}
exec(compile("import os\nimport numpy as np, pandas as pd\nfrom scipy import stats\n" + f"HERE = {HERE!r}\n" + src[i:j], "04_null", "exec"), ns)
stats, adj_matrix, EPI1K, EPI377 = ns["stats"], ns["adj_matrix"], ns["EPI1K"], ns["EPI377"]
A1, pool1 = adj_matrix("C2_CosMx1K", "all")
A3, pool3 = adj_matrix("C2_Xenium377", "all")
units = A1.index.intersection(A3.index)
tis = pd.Series([u.split("_")[1] for u in units], index=units)
tc = lambda v: v - v.groupby(tis).transform("mean")
rng = np.random.default_rng(0)
p1 = [g for g in pool1.index if g in A1]; p3 = [g for g in pool3.index if g in A3]
null = np.array([stats.spearmanr(tc(A1.loc[units, rng.choice(p1, len(EPI1K), replace=False)].mean(1)),
                                 tc(A3.loc[units, rng.choice(p3, len(EPI377), replace=False)].mean(1))).statistic for _ in range(1000)])
ref = pd.read_csv(f"{HERE}/block_agreement_null.csv").set_index("set").loc["all"]
assert np.isclose(np.median(null), ref.null_median) and np.isclose(np.quantile(null, .95), ref.null_95), (np.median(null), ref)
pd.DataFrame(dict(draw=range(1000), rho=null)).to_csv(f"{HERE}/block_agreement_null_draws.csv", index=False)
print("saved", len(null), np.median(null), np.quantile(null, .95))

"""EXPLORATORY (not pre-stated; written after 02/03 failed their replication rules).
Cohort 2 has the same 16 blocks on CosMx 1K and Xenium 377 (serial sections). Ask whether block-level readouts agree
across platforms, independently of the pathologist inflamed/non-inflamed label:
  (a) epithelial UP_EPI composite (control-adjusted; 1K genes vs 377 genes, no gene in common except DMBT1) 1K vs 377
  (b) plasma IgG share (1K, marker-defined, thinned) vs epithelial UP_EPI on 377 (different section and platform, so
      shared spillover / density / segmentation artefacts cannot produce the correlation) and on 1K
Spearman over blocks, raw and tissue-centred; exact permutation-free P from scipy (n = 15-16, small).
Output: block_agreement.csv
"""
import os
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
C = pd.read_csv(f"{HERE}/epi_composites.csv")
C = C[(C.set == "all") & (C.dataset.isin(["C2_CosMx1K", "C2_Xenium377"]))]
C = C[((C.dataset == "C2_CosMx1K") & (C.scope == "1K")) | ((C.dataset == "C2_Xenium377") & (C.scope == "377"))]
W = C.pivot_table(index=["unit", "tissue", "state"], columns=["dataset", "gene"], values="adj")
W.columns = [f"{'1K' if d == 'C2_CosMx1K' else '377'}{g}" for d, g in W.columns]
I = pd.read_csv(f"{HERE}/iso_units.csv")
I = I[(I.dataset == "C2_CosMx1K") & (I.definition == "marker") & (I.version == "thin") & (I.n_pc >= 20)].set_index("unit")
W = W.reset_index().set_index("unit")
W["igg_share_1K"] = I.igg_share
W["igg_logit_1K"] = np.log(W.igg_share_1K / (1 - W.igg_share_1K))
W["inflamed"] = (W.state == "Inflamed").astype(int)
W.to_csv(f"{HERE}/block_values.csv")
pairs = [("1K[UP_EPI]", "377[UP_EPI]"), ("1K[UP]", "377[UP]"), ("1K[UP_IFN]", "377[UP_IFN]"),
         ("igg_logit_1K", "377[UP_EPI]"), ("igg_logit_1K", "1K[UP_EPI]"), ("igg_logit_1K", "377[DOWN]"),
         ("377[UP_EPI]", "377[DOWN]")]
rows = []
for a, b in pairs:
    for centred in (False, True):
        d = W[[a, b, "tissue"]].dropna()
        if centred:
            d[[a, b]] = d[[a, b]] - d.groupby("tissue")[[a, b]].transform("mean")
        r = stats.spearmanr(d[a], d[b])
        rows.append(dict(x=a, y=b, tissue_centred=centred, n=len(d), rho=r.statistic, p=r.pvalue))
R = pd.DataFrame(rows)
R.to_csv(f"{HERE}/block_agreement.csv", index=False)
pd.set_option("display.width", 200)
print(W[["tissue", "state", "1K[UP_EPI]", "377[UP_EPI]", "377[DOWN]", "igg_share_1K"]].sort_values(["tissue", "state"]).round(2).to_string())
print(R.round(4).to_string(index=False))

# ---- controls for (a): interior set, and random detection-matched gene sets (generic epithelial-quality null) ----
import re
src = open(f"{HERE}/03_epithelial.py").read()
CAND = set(re.findall(r"[A-Z0-9/-]+", " ".join(re.findall(r'"([A-Z0-9/ -]+)"\.split\(\)', src))))
CTRL_EXCL = re.compile(r"^(IG[HKL]|JCHAIN|HLA-|CXCL|CCL|S100|GBP|IFI|ISG|MX[12]$|OAS|STAT|IRF|CD74|CIITA|SAA|REG|DEFA|LCN|DUOX|"
                       r"NOS|PI3|MMP|TNF|IL\d|C[1-9][A-Z]?$|CFB|SERPIN|Neg|NEG|System|BLANK|Blank|Unassigned|antisense|Deprecated|Intergenic)")
assert len(CAND) == 46 and {"LCN2", "SAA1/2", "HLA-DRA", "SLC26A2"} <= CAND, sorted(CAND)  # gene lists parsed from 03
pb = pd.read_parquet(f"{HERE}/epi_pb.parquet")
pb = pb[pb.dataset.isin(["C2_CosMx1K", "C2_Xenium377"])]


def adj_matrix(ds, st):
    s = pb[(pb.dataset == ds) & (pb.set == st)].groupby(["unit", "gene"])[["sum", "ndet"]].sum().reset_index()
    nc = pb[(pb.dataset == ds) & (pb.set == st)].drop_duplicates("section").groupby("unit").ncell.sum()
    s = s[s.unit.map(nc) >= 100]
    tot = s.groupby("unit")["sum"].transform("sum")
    L = s.assign(l=np.log2(1e6 * s["sum"] / tot + 1)).pivot(index="unit", columns="gene", values="l")
    a = pb[(pb.dataset == ds) & (pb.set == "all")].groupby("gene")[["ndet", "ncell"]].sum()
    det = a.ndet / pb[(pb.dataset == ds) & (pb.set == "all")].drop_duplicates("section").ncell.sum()
    pool = det[(det > 0) & ~det.index.isin(CAND) & ~det.index.to_series().str.match(CTRL_EXCL)]
    A = {}
    for g in L.columns:
        if det.get(g, 0) <= 0:
            continue
        c = (np.log10(pool.drop(g, errors="ignore")) - np.log10(det[g])).abs().nsmallest(20).index
        A[g] = L[g] - L[c].mean(1)
    return pd.DataFrame(A), pool


EPI1K = ["LCN2", "REG1A", "CXCL5", "CXCL8", "SAA1/2", "DMBT1", "CEACAM6", "OLFM4"]
EPI377 = ["CXCL2", "CXCL6", "DMBT1", "CFB", "SERPINB3"]
out = []
for st in ("all", "interior"):
    A1, pool1 = adj_matrix("C2_CosMx1K", st)
    A3, pool3 = adj_matrix("C2_Xenium377", st)
    units = A1.index.intersection(A3.index)
    tis = pd.Series([u.split("_")[1] for u in units], index=units)
    tc = lambda v: v - v.groupby(tis).transform("mean")
    obs = stats.spearmanr(tc(A1.loc[units, EPI1K].mean(1)), tc(A3.loc[units, EPI377].mean(1))).statistic
    rng = np.random.default_rng(0)
    p1 = [g for g in pool1.index if g in A1]; p3 = [g for g in pool3.index if g in A3]
    null = [stats.spearmanr(tc(A1.loc[units, rng.choice(p1, len(EPI1K), replace=False)].mean(1)),
                            tc(A3.loc[units, rng.choice(p3, len(EPI377), replace=False)].mean(1))).statistic for _ in range(1000)]
    null = np.array(null)
    out.append(dict(set=st, n=len(units), rho_obs=obs, null_median=np.median(null), null_95=np.quantile(null, 0.95),
                    p_perm=(1 + (null >= obs).sum()) / 1001))
N = pd.DataFrame(out)
N.to_csv(f"{HERE}/block_agreement_null.csv", index=False)
print("\nUP_EPI 1K vs 377 agreement (tissue-centred) vs 1,000 random non-candidate gene sets of the same sizes:")
print(N.round(4).to_string(index=False))

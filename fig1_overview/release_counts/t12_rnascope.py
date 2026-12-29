"""Task 12: RNAscope PPIB vs CosMx (ED Fig 3c source). Recompute Pearson/Spearman with and without sample 11
and re-plot. Source (read-only): Projects/Old projects/202202_SAHA/Collaborations/RNAscope/RNAScope_Comparison.xlsx
Outputs: t12_rnascope_stats.csv, t12_rnascope_panel.png/.pdf (next to this script)."""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = Path(f"{SAHA_DATA_DIR}/Projects/Old projects/202202_SAHA/"
           "Collaborations/RNAscope/RNAScope_Comparison.xlsx")
OUT = Path(SAHA_DATA_DIR, "analysis/A_verify")
X = "Mean number of dots per cell"  # RNAscope PPIB dots/cell
YS = {"CosMx RNA Mean RNA Count": "CosMx mean transcripts/cell (all probes)",
      "CosMx RNA Mean Feature Count": "CosMx mean genes/cell"}
OUTLIER = 11  # dropped in TODO.md decision; no criterion documented in any file found

df = pd.read_excel(SRC)
assert len(df) == 12 and df["Sample ID"].tolist() == list(range(1, 13))

rows = []
for y in YS:
    for label, d in [("all_n12", df), ("drop11_n11", df[df["Sample ID"] != OUTLIER])]:
        pr, pp = stats.pearsonr(d[X], d[y])
        sr, sp = stats.spearmanr(d[X], d[y])
        rows.append(dict(y=y, set=label, n=len(d), pearson_r=pr, pearson_p=pp, spearman_rho=sr, spearman_p=sp))
    # Would a standard criterion flag sample 11? OLS influence on all 12.
    fit = sm.OLS(df[y], sm.add_constant(df[X])).fit()
    inf = fit.get_influence()
    for sid, rs, cd in zip(df["Sample ID"], inf.resid_studentized_external, inf.cooks_distance[0]):
        rows.append(dict(y=y, set=f"influence_sample{sid}", n=12, ext_studentized_resid=rs, cooks_d=cd))
st = pd.DataFrame(rows)
st.to_csv(OUT / "t12_rnascope_stats.csv", index=False)
with pd.option_context("display.width", 200, "display.float_format", "{:.4g}".format):
    print(st.to_string())

# self-check against the numbers on the April 2025 panel (12 samples) and TODO.md (drop 11)
s = st.set_index(["y", "set"])
assert round(s.loc[("CosMx RNA Mean RNA Count", "all_n12"), "pearson_r"], 2) == 0.79
assert round(s.loc[("CosMx RNA Mean RNA Count", "all_n12"), "spearman_rho"], 2) == 0.63
assert round(s.loc[("CosMx RNA Mean Feature Count", "all_n12"), "spearman_rho"], 2) == 0.14

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, (y, ylab) in zip(axes, YS.items()):
    keep = df["Sample ID"] != OUTLIER
    k = df[keep]
    ax.scatter(k[X], k[y], s=22, c="k")
    ax.scatter(df.loc[~keep, X], df.loc[~keep, y], s=40, facecolors="none", edgecolors="crimson",
               label=f"sample {OUTLIER} (excluded)")
    for sid, xv, yv in zip(df["Sample ID"], df[X], df[y]):
        ax.annotate(str(sid), (xv, yv), xytext=(3, 3), textcoords="offset points", fontsize=7)
    fit = sm.OLS(k[y], sm.add_constant(k[X])).fit()
    xs = np.linspace(df[X].min(), df[X].max(), 100)
    pr = fit.get_prediction(sm.add_constant(xs)).summary_frame(alpha=0.05)
    ax.plot(xs, pr["mean"], "--", c="grey")
    ax.fill_between(xs, pr["mean_ci_lower"], pr["mean_ci_upper"], color="grey", alpha=0.25)
    a, b = s.loc[(y, "drop11_n11")], s.loc[(y, "all_n12")]
    ax.set_title(f"n = 11: Pearson r = {a.pearson_r:.2f} (p = {a.pearson_p:.1e}), "
                 f"Spearman ρ = {a.spearman_rho:.2f}\n"
                 f"n = 12: Pearson r = {b.pearson_r:.2f}, Spearman ρ = {b.spearman_rho:.2f}", fontsize=9)
    ax.set_xlabel("RNAscope PPIB mean dots per cell")
    ax.set_ylabel(ylab)
    ax.legend(fontsize=7, loc="lower right")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"t12_rnascope_panel.{ext}", dpi=300)

"""Candidate S9F preview: CXCR4 interior-minus-distal gradient vs 10 detection-matched control genes, per organ.
Inputs: t3_egress_controls.csv, t3_egress_tests.csv (01_sweep.py). Output: figures/_work/png/cxcr4_S9F_preview.{png,pdf}
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import sys
import numpy as np, pandas as pd

HERE = f"{SAHA_DATA_DIR}/analysis/A_verify/score_confound_sweep"
FIG = f"{SAHA_DATA_DIR}/manuscript/figures"
sys.path.insert(0, FIG)
import style as S

d = pd.read_csv(f"{HERE}/t3_egress_controls.csv")
t = pd.read_csv(f"{HERE}/t3_egress_tests.csv")
ctrl = [c for c in d.columns if c.startswith("ctrl_")]
d["ctrl_med"] = d[ctrl].median(1)
ORG = ["APE", "ILE", "COL"]

fig, ax = S.panel_fig(80, 45)
fig.subplots_adjust(left=.15, right=.98, top=.70, bottom=.16)
rng = np.random.default_rng(0)
for i, o in enumerate(ORG):
    u = d[d.organ == o]
    lo, hi = u.ctrl_med.min(), u.ctrl_med.max()
    ax.add_patch(__import__("matplotlib").patches.Rectangle((i - .32, lo), .64, hi - lo, color="0.88", lw=0, zorder=1))
    ax.scatter(i + rng.uniform(-.12, .12, len(u)) - .0, u.ctrl_med, s=5, color=S.NULL, lw=0, zorder=2)
    ax.scatter(i + rng.uniform(-.14, .14, len(u)), u.CXCR4_only, s=9, color=S.ORGAN_COL[o], lw=0, zorder=3)
    m = u.CXCR4_only.median()
    ax.plot([i - .26, i + .26], [m, m], color="k", lw=.9, zorder=4)
    r = t[(t.organ == o) & t.test.str.startswith("CXCR4_only")].iloc[0]
    p = r.p
    ptxt = f"P = {p:.1e}".replace("e-0", " × 10$^{-") + "}$" if p < 0.001 else f"P = {p:.2g}"
    ax.text(i, 1.02, f"{int(r.n_pos)}/{int(r.n)}\n{ptxt}", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=6.5, linespacing=1.0)
ax.axhline(0, color="0.6", lw=.4, zorder=0)
ax.set_xticks(range(3), [f"{S.ORGAN_NAME[o]}\n({o})" for o in ORG])
ax.tick_params(axis="x", length=0)
ax.set_xlim(-.6, 2.6)
ax.set_ylabel("Interior − distal\n(z, IGH$^+$ cells)", labelpad=1)
op = t[t.test == "APE vs COL donor MWU: original"].p.iloc[0]
cp = t[t.test == "APE vs COL donor MWU: CXCR4_only"].p.iloc[0]
fig.text(.01, .995, "CXCR4 (colour) vs 10 detection-matched controls (grey)\n"
         f"APE vs COL, donors: score P = {op:.2g}; CXCR4 alone P = {cp:.2g}",
         fontsize=6.5, va="top", ha="left", linespacing=1.1)
for ext in ("png", "pdf"):
    fig.savefig(f"{FIG}/_work/png/cxcr4_S9F_preview.{ext}", dpi=450)
print("saved")

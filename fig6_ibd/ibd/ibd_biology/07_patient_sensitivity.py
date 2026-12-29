"""Patient-aware sensitivity for Fig 6E/6F (added 2026-11-19, post hoc, after review).
16 cohort 2 blocks come from 11 patients (5 contribute ileum + rectum). Re-tests
(1) cross-platform score agreement and (2) plasma-share link with blocks averaged per
patient, leave-one-patient-out ranges, and BH across all cross-platform tests of all
10 outcomes (broader family than the pre-stated per-family/per-direction BH).
Inputs: axis_block_values.csv, axis_tests.csv. Output: patient_sensitivity.csv
"""
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

d = pd.read_csv("axis_block_values.csv")
d["patient"] = d.unit.str.split("_").str[0]
num = [c for c in d.columns if c.startswith(("S1K", "S377", "CLR_", "OE_", "IgG"))]
c = d[num].sub(d.groupby("tissue")[num].transform("mean"))  # tissue-centred, as in 05
c["patient"] = d.patient
pat = c.groupby("patient")[num].mean()

pairs = [("score_agreement", "S1K", "S377"),
         ("plasma S377->1K", "S377", "CLR_Plasma@1K"),
         ("plasma S1K->377", "S1K", "CLR_Plasma@377")]
rows = []
for name, a, b in pairs:
    rb, pb = spearmanr(c[a], c[b]); rp, pp = spearmanr(pat[a], pat[b])
    lopo = [spearmanr(c.loc[c.patient != q, a], c.loc[c.patient != q, b])[0] for q in c.patient.unique()]
    rows.append(dict(test=name, rho_block=rb, p_block=pb, n_block=len(c), rho_patient=rp,
                     p_patient=pp, n_patient=len(pat), lopo_min=min(lopo), lopo_max=max(lopo)))
out = pd.DataFrame(rows)

t = pd.read_csv("axis_tests.csv")
x = t[(t.kind == "cross") & (t["mode"] == "centred")].copy()
x["q_all_cross"] = multipletests(x.p, method="fdr_bh")[1]
pl = x[x.outcome == "CLR_Plasma"].set_index("direction").q_all_cross
out["q_all_cross_tests"] = [None, pl.get("S377->1K"), pl.get("S1K->377")]
out["n_cross_tests"] = len(x)
out.to_csv("patient_sensitivity.csv", index=False)
print(out.round(3).to_string())

assert d.patient.nunique() == 11 and len(d) == 16  # check: block/patient structure unchanged

"""How many matched blocks does a new cohort need? (2026-11-19, follow-up to 01; post hoc, descriptive).
Offsets estimated from k randomly chosen cohort 2 patients (all their blocks on both platforms), evaluated on the
remaining patients' blocks: M1 gene RMSE and M3 rectum-vs-ileum cross-platform contrast r (as in 01).
Also k = "SAHA frozen + k" (training = SAHA healthy + k cohort 2 patients) to ask whether SAHA data help.
200 random patient subsets per k. Output: learning_curve.csv
"""
import numpy as np, pandas as pd
from pathlib import Path
import importlib.util
spec = importlib.util.spec_from_file_location("fc", Path(__file__).with_name("01_frozen_calibration.py"))
# reuse data loading only (01 runs its bootstrap on import; ponytail: acceptable, ~1 min)
fc = importlib.util.module_from_spec(spec); spec.loader.exec_module(fc)
C, X, test, patient, tissue, train_all = fc.C, fc.X, fc.test, fc.patient, fc.tissue, fc.train_all
rng = np.random.default_rng(1)
pats = patient.unique()


def evaluate(offset, ev):
    Cc, Xc = C.loc[ev] + offset, X.loc[ev]
    rmse = np.median(np.sqrt(((Xc.values - Cc.values) ** 2).mean(0)))
    a, b = [x for x in ev if tissue[x] == "rectum"], [x for x in ev if tissue[x] == "ileum"]
    if not a or not b:
        return rmse, np.nan
    truth = ((Cc.loc[a].mean() - Cc.loc[b].mean()) + (Xc.loc[a].mean() - Xc.loc[b].mean())) / 2
    rs = [np.corrcoef(truth, m)[0, 1] for m in (Xc.loc[a].mean() - Cc.loc[b].mean(), Cc.loc[a].mean() - Xc.loc[b].mean())]
    return rmse, np.mean(rs)


rows = []
for k in [0, 1, 2, 3, 5, 8]:
    for rep in range(200 if k else 1):
        cal_p = rng.choice(pats, k, replace=False) if k else []
        cal = [b for b in test if patient[b] in cal_p]
        ev = [b for b in test if patient[b] not in cal_p]
        for src, tr in (("cohort2_only", cal), ("SAHA+cohort2", train_all + cal)):
            if not tr:
                continue
            o = (X.loc[tr] - C.loc[tr]).mean()
            rmse, r = evaluate(o, ev)
            rows.append(dict(k_patients=k, n_cal_blocks=len(cal), source=src, rep=rep, rmse=rmse, contrast_r=r))
L = pd.DataFrame(rows)
L.to_csv(Path(__file__).with_name("learning_curve.csv"), index=False)
S = L.groupby(["source", "k_patients"]).agg(n_cal_blocks=("n_cal_blocks", "median"), rmse_med=("rmse", "median"),
                                             rmse_q90=("rmse", lambda v: v.quantile(.9)), r_med=("contrast_r", "median"),
                                             r_q10=("contrast_r", lambda v: v.quantile(.1)))
S.round(3).to_csv(Path(__file__).with_name("learning_curve_summary.csv"))
print(S.round(3).to_string())

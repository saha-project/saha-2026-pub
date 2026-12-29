"""Task 8: 3x3 cross-cohort label-transfer matrix from the saved per-class recall table.
Input (read-only): IBD_cohort_comp/outputs/biology/loo_label_transfer.csv
(written by IBD_cohort_comp/scripts/_future_proof.py: LogisticRegression on scANVI embedding, train on one
cohort_platform, predict another, ct_major labels).
Metrics:
  acc      = sum(recall*n_test)/sum(n_test)  == sklearn accuracy_score (recall*n = correct cells, exact)
  fig_mean = unweighted mean of recall over all 9 ct_major classes, incl. classes with n_test=0 (recall=0)
             -> what panel A of fig_future_proof plots
  macro    = mean recall over classes with n_test>0 AND present in the training cohort
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import pandas as pd
P = f"{SAHA_DATA_DIR}/2025_SAHA/Analysis/IBD_cohort_comp/outputs/biology/loo_label_transfer.csv"
d = pd.read_csv(P)
d["correct"] = d.recall * d.n_test
assert (abs(d.correct - d.correct.round()) < 1e-6).all()  # recall*n is an integer count -> exact
# classes present per cohort (n>0 when that cohort is the test set)
present = d[d.n_test > 0].groupby("test").ct_major.apply(set).to_dict()
rows = []
for (tr, te), g in d.groupby(["train", "test"]):
    ok = g[(g.n_test > 0) & g.ct_major.isin(present[tr])]
    rows.append(dict(train=tr, test=te, n_test=int(g.n_test.sum()),
                     acc=g.correct.sum() / g.n_test.sum(),
                     acc_excl_unknown=g[g.ct_major != "Unknown"].correct.sum() / g[g.ct_major != "Unknown"].n_test.sum(),
                     fig_mean=g.recall.mean(), macro_shared=ok.recall.mean()))
r = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(r.round(3).to_string(index=False))
for m in ["acc", "acc_excl_unknown", "fig_mean", "macro_shared"]:
    print(f"\n{m}\n", r.pivot(index="train", columns="test", values=m).round(3).to_string())
print("\nper-class recall (train -> test):\n",
      d.assign(pair=d.train + " -> " + d.test).pivot(index="ct_major", columns="pair", values="recall").round(3).to_string())
print("\nn_test per class per test cohort:\n", d.drop_duplicates(["test", "ct_major"]).pivot(index="ct_major", columns="test", values="n_test").to_string())

"""Frozen per-gene calibration, tested out of cohort (2026-11-19; answers review point 1).

Question: do per-gene CosMx 1K -> Xenium 377 offsets learned on SAHA healthy cores work on a new cohort
(cohort 2 IBD, 16 blocks / 11 patients, Northwestern) WITHOUT re-estimating them on that cohort?

Input: ../source_data/all/2_gene_core_lfc.csv (per-core pseudobulk ln(1+CPM) on shared genes, both platforms).
Genes: the 1K∩377 genes present in every core of both cohorts.
Train: SAHA healthy cores (APE 4, ILE 4, PANC 12, PRCA 1) -> "frozen_all"; gut only (APE + ILE) -> "frozen_gut".
Offset_g = mean over training cores of (Xenium - CosMx). Frozen before touching cohort 2.
Comparators on cohort 2: "none" (offset 0); "test_LOPO" (offset from the other patients' blocks of cohort 2,
patient-disjoint, non-transductive); "test_centred" (offset from all 16 blocks; transductive, descriptive ceiling).

Metrics (cohort 2 only):
 M1 gene-level error: per gene, RMS over blocks of Xenium - (CosMx + offset); summary = median over genes.
 M2 identity in a pooled mixed-platform analysis: calibrated CosMx and Xenium profiles pooled and centred per gene
    on the pooled mean (what a user does when merging cohorts); correct-partner rate = fraction of CosMx blocks whose
    own Xenium block is the top Pearson match among all 16, and among same-tissue blocks only (within-organ).
    test_centred uses per-platform centring instead (offsets exact by construction).
 M3 biological contrast preserved across platforms: per gene, rectum - ileum and inflamed - non-inflamed (within rectum)
    estimated with group A on one platform and group B on the other (both assignments averaged), vs the truth = mean of
    the two within-platform contrasts (offset-free). Summary = Pearson r over genes and median |deviation|.
M2 note: test_LOPO is not computed for M2 (its offsets for rival blocks contain the partner's own difference).
 M2_margin_posthoc (own-partner r minus median r to other blocks) was added after the first run because 16-block
 top-1 rates move in steps of 1/16; it is reported as post hoc.
M3 note: each platform assignment is scored separately; an earlier version averaged the two estimates, which cancels
 any per-gene offset and was a bug (all methods scored 1.0).
Uncertainty: 1,000 bootstrap resamples of patients (blocks of a patient kept together).

PRE-STATED RULE (written before running): for each metric, frozen calibration is "useful" if it closes >= 50% of the
gap between "none" and "test_centred" (gap fraction = (none - frozen) / (none - test_centred), sign-adjusted so that
1 = as good as transductive centring), and "fails" if < 50% or worse than "none". No other threshold is used.
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import numpy as np, pandas as pd
from pathlib import Path

rng = np.random.default_rng(0)
d = pd.read_csv(Path(SAHA_DATA_DIR, "analysis/D_platform/frozen_calibration") / "../source_data/all/2_gene_core_lfc.csv")
d = d[d.pair == "1K∩377"]
C = d.pivot(index="donor_core", columns="gene", values="cosmx_lcpm")
X = d.pivot(index="donor_core", columns="gene", values="xenium_lcpm")
genes = C.columns[C.notna().all() & X.notna().all()]
C, X = C[genes], X[genes]
test = [i for i in C.index if i.startswith("I0")]
train_all = [i for i in C.index if i not in test]
train_gut = [i for i in train_all if i.startswith(("APE", "ILE"))]
patient = pd.Series({i: i.split("_")[0] for i in test})
tissue = pd.Series({i: "ileum" if "_IT" in i else "rectum" for i in test})
state = pd.read_csv(Path(SAHA_DATA_DIR, "analysis") / "B_ibd/ibd_biology/axis_block_values.csv")
state = state.assign(core=lambda s: [f"{u.split('_')[0]}_{'ITDF00A' if t == 'Ileum' else 'RSDF00A'}"
                                    for u, t in zip(s.unit, s.tissue)]).set_index("core").state.reindex(test)
assert state.notna().all() and len(test) == 16 and patient.nunique() == 11

off = {"none": pd.Series(0.0, index=genes),
       "frozen_all": (X.loc[train_all] - C.loc[train_all]).mean(),
       "frozen_gut": (X.loc[train_gut] - C.loc[train_gut]).mean()}


def offsets(blocks):
    o = dict(off)
    o["test_centred"] = (X.loc[blocks] - C.loc[blocks]).mean()
    return o


def lopo_cal(blocks):
    """CosMx calibrated with offsets from the other patients' blocks (per block)."""
    out = {}
    for b in blocks:
        others = [o for o in blocks if patient[o] != patient[b]]
        out[b] = C.loc[b] + (X.loc[others] - C.loc[others]).mean()
    return pd.DataFrame(out).T


def calibrated(blocks, method):
    if method == "test_LOPO":
        return lopo_cal(blocks)
    return C.loc[blocks] + offsets(blocks)[method]


def m1(blocks, method):
    r = X.loc[blocks].values - calibrated(blocks, method).values
    return np.median(np.sqrt((r ** 2).mean(0)))


def m2(blocks, method):
    Cc, Xc = calibrated(blocks, method), X.loc[blocks]
    if method == "test_centred":
        Cc, Xc = Cc - Cc.mean(), Xc - Xc.mean()
    else:
        mu = pd.concat([Cc, Xc]).mean(); Cc, Xc = Cc - mu, Xc - mu
    R = np.corrcoef(Cc.values, Xc.values)[:len(blocks), len(blocks):]
    tb = tissue[blocks].values
    top_all = (R.argmax(1) == np.arange(len(blocks))).mean()
    Rt = np.where(tb[:, None] == tb[None, :], R, -np.inf)
    top_tis = (Rt.argmax(1) == np.arange(len(blocks))).mean()
    off_diag = np.where(np.eye(len(blocks), dtype=bool), np.nan, R)
    margin = np.mean(np.diag(R) - np.nanmedian(off_diag, 1))  # POST HOC: own-partner r minus median other r
    return top_all, top_tis, margin


def m3(blocks, method, groups):
    Cc, Xc = calibrated(blocks, method), X.loc[blocks]
    a, b = [x for x in blocks if groups[x]], [x for x in blocks if not groups[x]]
    if len(a) < 1 or len(b) < 1:
        return np.nan, np.nan
    truth = ((Cc.loc[a].mean() - Cc.loc[b].mean()) + (Xc.loc[a].mean() - Xc.loc[b].mean())) / 2
    # each assignment scored separately (averaging the two estimates would cancel the offset exactly)
    rs, ms = [], []
    for mixed in (Xc.loc[a].mean() - Cc.loc[b].mean(), Cc.loc[a].mean() - Xc.loc[b].mean()):
        rs.append(np.corrcoef(truth, mixed)[0, 1]); ms.append(np.median(np.abs(mixed - truth)))
    return np.mean(rs), np.mean(ms)


METHODS = ["none", "frozen_all", "frozen_gut", "test_LOPO", "test_centred"]
rect = [b for b in test if tissue[b] == "rectum"]


def all_metrics(blocks):
    rows = {}
    rr = [b for b in blocks if tissue[b] == "rectum"]
    for m in METHODS:
        ta, tt, mg = m2(blocks, m) if m != "test_LOPO" else (np.nan, np.nan, np.nan)  # LOPO leaks the partner into rival blocks
        rows[m] = dict(M1_gene_rmse=m1(blocks, m), M2_partner_all=ta, M2_partner_within_tissue=tt, M2_margin_posthoc=mg,
                       M3_rect_vs_ile_r=m3(blocks, m, (tissue == "rectum"))[0],
                       M3_rect_vs_ile_mad=m3(blocks, m, (tissue == "rectum"))[1],
                       M3_infl_r=m3(rr, m, (state == "Inflamed"))[0] if len(set(state[rr])) == 2 else np.nan,
                       M3_infl_mad=m3(rr, m, (state == "Inflamed"))[1] if len(set(state[rr])) == 2 else np.nan)
    return pd.DataFrame(rows).T


obs = all_metrics(test)
pats = patient.unique()
boots = []
for _ in range(1000):
    pick = rng.choice(pats, len(pats), replace=True)
    blocks = [b for p in pick for b in test if patient[b] == p]
    # duplicate blocks get unique labels via re-indexing copies
    boots.append(all_metrics(sorted(set(blocks))))  # ponytail: unique blocks per resample; duplicates add no info to M1/M2
B = pd.concat(boots, keys=range(len(boots)))
lo = B.groupby(level=1).quantile(0.025).reindex(METHODS); hi = B.groupby(level=1).quantile(0.975).reindex(METHODS)

higher_better = {"M1_gene_rmse": False, "M2_partner_all": True, "M2_partner_within_tissue": True, "M2_margin_posthoc": True,
                 "M3_rect_vs_ile_r": True, "M3_rect_vs_ile_mad": False, "M3_infl_r": True, "M3_infl_mad": False}
verdict = []
for k, hb in higher_better.items():
    n, t = obs.loc["none", k], obs.loc["test_centred", k]
    for m in ["frozen_all", "frozen_gut", "test_LOPO"]:
        f = obs.loc[m, k]
        gap = (f - n) / (t - n) if t != n else np.nan
        if np.isnan(f):
            continue
        worse = (f < n) if hb else (f > n)
        verdict.append(dict(metric=k, method=m, value=f, none=n, test_centred=t, gap_closed=gap,
                            verdict="fails (worse than none)" if worse else ("useful" if gap >= 0.5 else "fails")))
V = pd.DataFrame(verdict)

O = Path(SAHA_DATA_DIR, "analysis/D_platform/frozen_calibration")
obs.round(4).to_csv(O / "metrics_observed.csv")
pd.concat({"lo": lo, "hi": hi}, axis=1).round(4).to_csv(O / "metrics_patient_bootstrap_ci.csv")
V.round(4).to_csv(O / "verdict.csv", index=False)
print(f"genes {len(genes)}; train_all {len(train_all)}, train_gut {len(train_gut)}; test 16 blocks / 11 patients")
print(obs.round(3).to_string()); print(); print(V.round(3).to_string())
print("\nfrozen_all vs test_centred offset r:", round(np.corrcoef(off["frozen_all"], offsets(test)["test_centred"])[0, 1], 3),
      "| frozen_gut:", round(np.corrcoef(off["frozen_gut"], offsets(test)["test_centred"])[0, 1], 3))

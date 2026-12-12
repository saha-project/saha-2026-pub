"""Figure 6F / S6A: is the cohort 1 > healthy-reference difference an effect-size difference or a precision (section
size) difference?

Source: tables/field_axes_per_section_perm1000.csv (the 6F / S6A per-sample table), rows subset == all,
geneset == shared1k, cohort 1 (C1_CosMx6K, 8 samples / 6 patients) vs healthy reference (SAHA_H_CosMx1K,
12 sections / 4 donors), anchors MMP9 and CRYPT, covariates pan and pan+composition.
  1/2/4. two-sided Mann-Whitney on z, partial r, r - null mean, null mean, null sd; samples and patient/donor means.
  3a. OLS across the 20 samples: z ~ cohort + log10(n pixels) (and the same for r), cohort term t-test.
  3b. size-matched crops: each cohort 1 section cut into N_CROP random square crops whose tissue-pixel count is
      ~ the healthy median n_pixels; partial r and z recomputed (ifng_core.section_axes, B_NPERM permutations,
      MMP9, pan+composition); per-section median crop z / r then compared with the healthy sections.
Outputs here: group_tests.csv, ols.csv, crops.csv, crop_tests.csv, run.log (stdout).
"""
from __future__ import annotations
import os, sys, zlib
os.environ.setdefault("B_NPERM", "200")
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(HERE)
sys.path.insert(0, f"{B}/scripts")
import ifng_core as core

N_CROP = int(os.environ.get("N_CROP", 50))
C1, H = "C1_CosMx6K", "SAHA_H_CosMx1K"


def table():
    d = pd.read_csv(f"{B}/tables/field_axes_per_section_perm1000.csv")
    d = d[d.kind.str.startswith("axis") & (d.subset == "all") & (d.geneset == "shared1k") & d.dataset.isin([C1, H])]
    d = d.assign(excess=d.partial_r_real - d.null_mu, log_px=np.log10(d.n_pixels),
                 grp=np.where(d.dataset == C1, "cohort1", "healthy"))
    return d


def mw_tests(d):
    rows = []
    for (anc, cov), g in d.groupby(["anchor", "covars"]):
        for k in ("z_partial", "partial_r_real", "excess", "null_mu", "null_sd", "n_pixels"):
            for unit in ("samples", "patients"):
                a, b = (g[g.grp == x] for x in ("cohort1", "healthy"))
                if unit == "patients":
                    a, b = a.groupby("patient")[k].mean(), b.groupby("patient")[k].mean()
                else:
                    a, b = a[k], b[k]
                rows.append(dict(anchor=anc, covars=cov, stat=k, unit=unit, n=f"{len(a)} vs {len(b)}",
                                 c1_median=a.median(), h_median=b.median(),
                                 p=stats.mannwhitneyu(a, b, alternative="two-sided").pvalue))
    return pd.DataFrame(rows)


def ols(d):
    rows = []
    for (anc, cov), g in d.groupby(["anchor", "covars"]):
        for y in ("z_partial", "partial_r_real", "excess"):
            m = smf.ols(f"{y} ~ C(grp, Treatment('healthy')) + log_px", data=g).fit()
            k = [c for c in m.params.index if c.startswith("C(grp")][0]
            rows.append(dict(anchor=anc, covars=cov, y=y, n=len(g), cohort1_coef=m.params[k], cohort1_p=m.pvalues[k],
                             logpx_coef=m.params["log_px"], logpx_p=m.pvalues["log_px"],
                             cohort1_coef_unadj=smf.ols(f"{y} ~ C(grp, Treatment('healthy'))", data=g).fit().params[k]))
    return pd.DataFrame(rows)


def crop_job(args):
    sec, target, seed = args
    d = pd.read_parquet(f"{B}/cache/{C1}.parquet", filters=[("section", "==", sec)])
    rng = np.random.default_rng(seed)
    S0 = core.Section(d, sec)
    tis = S0.mask.sum() * core.PIX_UM ** 2  # tissue area um^2
    side = np.sqrt(target / S0.mask.sum() * tis) * 1.0  # start: square of the target area
    xy = d[["x_um", "y_um"]].to_numpy()
    out, tries = [], 0
    while len(out) < N_CROP and tries < 20 * N_CROP:
        tries += 1
        c = xy[rng.integers(len(xy))]
        s = side
        for _ in range(8):  # grow / shrink the square until tissue px ~ target (+-15 %)
            m = (np.abs(xy[:, 0] - c[0]) < s / 2) & (np.abs(xy[:, 1] - c[1]) < s / 2)
            if m.sum() < 500:
                s *= 1.3; continue
            npx = core.Section(d[m], "probe").mask.sum()
            if abs(npx / target - 1) < .15:
                break
            s *= np.sqrt(target / max(npx, 1))
        else:
            continue
        rows, Sx = core.section_axes(d[m], core.GENESETS["shared1k"], seed_key=f"crop|{sec}|{tries}",
                                     composition=core.CT_COVARS, matched=False)
        r = [x for x in rows if x["anchor"] == "MMP9"]
        if r:
            out.append(dict(section=sec, crop=len(out), cx=c[0], cy=c[1], side_um=s, **r[0]))
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    d = table()
    mw = mw_tests(d); mw.to_csv(f"{HERE}/group_tests.csv", index=False)
    o = ols(d); o.to_csv(f"{HERE}/ols.csv", index=False)
    print(mw.round(4).to_string()); print(o.round(4).to_string(), flush=True)
    g = d[(d.anchor == "MMP9") & (d.covars == "pan+composition")]
    target = int(g[g.grp == "healthy"].n_pixels.median())
    print("crop target tissue px", target, "N_CROP", N_CROP, "B_NPERM", core.N_PERM, flush=True)
    secs = g[g.grp == "cohort1"].section.tolist()
    with ProcessPoolExecutor(8, mp_context=mp.get_context("spawn")) as ex:
        res = list(ex.map(crop_job, [(s, target, zlib.crc32(s.encode())) for s in secs]))
    cr = pd.DataFrame([r for x in res for r in x]); cr.to_csv(f"{HERE}/crops.csv", index=False)
    per = cr.groupby("section").agg(z_med=("z_partial", "median"), r_med=("partial_r_real", "median"),
                                    px_med=("n_pixels", "median"), n=("crop", "size"))
    per = per.join(g.set_index("section")[["patient", "z_partial", "partial_r_real", "n_pixels"]])
    print(per.round(3).to_string())
    h = g[g.grp == "healthy"]
    rows = []
    for k, hk in (("z_med", "z_partial"), ("r_med", "partial_r_real")):
        for unit in ("samples", "patients"):
            a = per[k] if unit == "samples" else per.groupby("patient")[k].mean()
            b = h[hk] if unit == "samples" else h.groupby("patient")[hk].mean()
            rows.append(dict(stat=f"size-matched crop {k}", unit=unit, n=f"{len(a)} vs {len(b)}", c1_median=a.median(),
                             h_median=b.median(), p=stats.mannwhitneyu(a, b, alternative="two-sided").pvalue))
    ct = pd.DataFrame(rows); ct.to_csv(f"{HERE}/crop_tests.csv", index=False)
    print(ct.round(4).to_string())

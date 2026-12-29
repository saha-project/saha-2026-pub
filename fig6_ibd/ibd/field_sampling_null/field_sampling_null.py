"""Is the in-field MMP9+ excess (Figure 6E) a sampling artefact?

Per section: share of MMP9+ cells (MMP9 detected) inside vs outside the IFN-gamma field, with the round-7 field
definitions used in Figure 6E / S6F (q = 0.95, 8-connected components >= 4 grid px):
  cohort 1 (C1_CosMx6K)      : 16-gene score vs the I0400 CosMx 6K threshold (fields_per_section.csv)
  healthy ref (SAHA_H_CosMx1K): 9-gene score, leave-one-donor-out threshold (threshold_sensitivity common_LODO)
  cohort 2                   : its 04_fields_and_niche threshold (6K/5K: I0400 on the same panel; 1K: healthy ref)
Three checks:
  1. effect per section: diff = %MMP9+ in field - out of field; log2 ratio; same within myeloid cells only;
     composition-standardised O/E = observed in-field MMP9+ / expected from the out-of-field lineage rates applied to
     the in-field lineage mix (indirect standardisation over ct_major).
  2. spatial null: the field mask is moved within the section grid (random flip of the 4 axis flips x random
     toroidal shift), intersected with tissue; draws whose in-tissue field area is outside 0.5-2x the observed are
     rejected; N_NULL accepted draws per section. z_null = (obs - null mean) / null sd and empirical P (one-sided,
     excess), for diff, myeloid diff and O/E.
  3. group tests: Wilcoxon signed-rank in vs out within each group; cohort 1 vs healthy Mann-Whitney on samples and
     on patient / donor means.
Outputs here: per_section.csv, group_tests.csv, null_draws.parquet, run.log (stdout).
"""
from __future__ import annotations
import os, sys, zlib
import numpy as np
import pandas as pd
from scipy import ndimage, stats

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(HERE)
sys.path.insert(0, f"{B}/scripts"); sys.path.insert(0, f"{B}/threshold_sensitivity")
import ifng_core as core
import threshold_sensitivity as ts

N_NULL, MAX_TRY, Q = int(os.environ.get("FSN_NULL", 500)), 20000, 0.95
DS = {"C1_CosMx6K": "full", "SAHA_H_CosMx1K": "shared1k", "C2_CosMx6K": "full", "C2_Xenium5K": "full",
      "C2_CosMx1K": "shared1k"}
GROUP = {"C1_CosMx6K": "cohort 1", "SAHA_H_CosMx1K": "healthy reference", "C2_CosMx6K": "cohort 2 CosMx 6K",
         "C2_Xenium5K": "cohort 2 Xenium 5K", "C2_CosMx1K": "cohort 2 CosMx 1K"}


def components(fm):
    lab, n = ndimage.label(fm, structure=np.ones((3, 3)))
    if n == 0:
        return fm & False
    keep = np.r_[False, np.bincount(lab.ravel())[1:] >= ts.MIN_PX]
    return keep[lab]


def lodo_thresholds():
    d = pd.read_parquet(f"{B}/cache/{ts.H}.parquet")
    sc, pat = {}, {}
    for sec, sub in d.groupby("section", sort=False):
        sc[sec] = ts.score(core.Section(sub, sec), ts.SHARED); pat[sec] = sub.patient.iloc[0]
    return {sec: np.quantile(np.concatenate([v for s2, v in sc.items() if pat[s2] != pat[sec]]), Q) for sec in sc}


def effects(m, ct, inf):
    """m: MMP9+ (bool), ct: lineage, inf: in field (bool) -> dict of effect sizes."""
    fi, fo = m[inf].mean(), m[~inf].mean()
    my = ct == "Myeloid"
    mi = m[inf & my].mean() if (inf & my).sum() >= 10 else np.nan
    mo = m[~inf & my].mean() if (~inf & my).sum() >= 10 else np.nan
    rate_out = pd.Series(m[~inf]).groupby(ct[~inf]).mean()
    exp_in = pd.Series(ct[inf]).map(rate_out).fillna(fo).mean()
    return dict(f_in=fi, f_out=fo, diff=fi - fo, log2r=np.log2(fi / fo) if fi > 0 and fo > 0 else np.nan,
                my_in=mi, my_out=mo, my_diff=mi - mo, oe=fi / exp_in if exp_in > 0 else np.nan)


def run_section(ds, sec, sub, thr):
    S = core.Section(sub, sec)
    G = core.GENESETS[DS[ds]]["IFNG"]
    fm = components(S.mask & (S.field(G) / np.maximum(S.density, 1e-9) > thr))
    m, ct = (sub.MMP9.to_numpy() > 0), sub.ct_major.astype(str).to_numpy()
    tis = S.mask[S.iy, S.ix]  # cells on tissue pixels (all, by construction of the mask)
    m, ct, iy, ix = m[tis], ct[tis], S.iy[tis], S.ix[tis]
    inf = fm[iy, ix]
    row = dict(dataset=ds, group=GROUP[ds], section=sec, patient=sub.patient.iloc[0], state=sub.state.iloc[0],
               threshold=thr, frac_field=fm.sum() / S.mask.sum(), n_cells=int(len(m)), n_in=int(inf.sum()),
               n_myeloid_in=int((inf & (ct == "Myeloid")).sum()), n_mmp9=int(m.sum()))
    if inf.sum() < 20 or (~inf).sum() < 20:
        return row, None
    obs = effects(m, ct, inf)
    row.update(obs)
    rng = np.random.default_rng(zlib.crc32(f"fsn|{sec}".encode()))
    area0, ny, nx = fm.sum() / S.mask.sum(), *fm.shape
    null, tries = [], 0
    while len(null) < N_NULL and tries < MAX_TRY:
        tries += 1
        f = fm[::-1] if rng.random() < .5 else fm
        f = f[:, ::-1] if rng.random() < .5 else f
        f = np.roll(f, (rng.integers(ny), rng.integers(nx)), axis=(0, 1)) & S.mask
        a = f.sum() / S.mask.sum()
        if not (.5 * area0 <= a <= 2 * area0):
            continue
        i2 = f[iy, ix]
        if i2.sum() < 20 or (~i2).sum() < 20:
            continue
        e = effects(m, ct, i2)
        null.append(dict(diff=e["diff"], my_diff=e["my_diff"], oe=e["oe"], overlap=(f & fm).sum() / fm.sum()))
    nd = pd.DataFrame(null)
    row.update(n_null=len(nd), null_tries=tries, null_overlap_med=nd.overlap.median() if len(nd) else np.nan)
    for k in ("diff", "my_diff", "oe"):
        v = nd[k].dropna().to_numpy() if len(nd) else np.array([])
        if len(v) >= 50 and np.isfinite(obs[k]):
            row[f"null_{k}_mu"], row[f"null_{k}_lo"], row[f"null_{k}_hi"] = v.mean(), *np.quantile(v, [.025, .975])
            row[f"z_{k}"] = (obs[k] - v.mean()) / v.std() if v.std() > 0 else np.nan
            row[f"p_{k}"] = (1 + (v >= obs[k]).sum()) / (1 + len(v))
    return row, nd.assign(section=sec, dataset=ds) if len(nd) else None


def group_tests(ps):
    rows = []
    for g, d in ps.groupby("group"):
        d = d.dropna(subset=["diff"])
        for k, (a, b) in {"all cells": ("f_in", "f_out"), "myeloid": ("my_in", "my_out")}.items():
            dd = d.dropna(subset=[a, b])
            if len(dd) >= 3:
                rows.append(dict(test=f"in vs out ({k}), Wilcoxon signed-rank", group=g, n=len(dd),
                                 median_in=dd[a].median(), median_out=dd[b].median(),
                                 n_in_gt_out=int((dd[a] > dd[b]).sum()),
                                 p=stats.wilcoxon(dd[a], dd[b]).pvalue))
        for k in ("oe", "z_diff"):
            dd = d[k].dropna()
            if len(dd) >= 3:
                rows.append(dict(test=f"{k} vs {1 if k == 'oe' else 0}, Wilcoxon signed-rank", group=g, n=len(dd),
                                 median_in=dd.median(), n_in_gt_out=int((dd > (1 if k == 'oe' else 0)).sum()),
                                 p=stats.wilcoxon(dd - (1 if k == "oe" else 0)).pvalue))
    c1, h = ps[ps.group == "cohort 1"], ps[ps.group == "healthy reference"]
    for k in ("diff", "log2r", "my_diff", "oe", "z_diff", "z_my_diff", "z_oe"):
        a, b = c1.dropna(subset=[k]), h.dropna(subset=[k])
        for unit, x, y in (("samples", a[k], b[k]), ("patients", a.groupby("patient")[k].mean(),
                                                     b.groupby("patient")[k].mean())):
            rows.append(dict(test=f"cohort 1 vs healthy, {k}, Mann-Whitney ({unit})", group="C1 vs H",
                             n=f"{len(x)} vs {len(y)}", median_in=x.median(), median_out=y.median(),
                             p=stats.mannwhitneyu(x, y, alternative="two-sided").pvalue))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    fs = pd.read_csv(f"{B}/tables/fields_per_section.csv")
    fs = fs[fs.q == Q].set_index(["dataset", "section"]).threshold
    lodo = lodo_thresholds()
    rows, nulls = [], []
    for ds in DS:
        d = pd.read_parquet(f"{B}/cache/{ds}.parquet")
        for sec, sub in d.groupby("section", sort=False):
            thr = lodo[sec] if ds == ts.H else fs.loc[(ds, sec)]
            r, nd = run_section(ds, sec, sub.reset_index(drop=True), thr)
            rows.append(r); nulls.append(nd)
            print(ds, sec, round(100 * r["frac_field"], 1), {k: round(v, 4) for k, v in r.items()
                  if k in ("f_in", "f_out", "my_in", "my_out", "oe", "z_diff", "p_diff", "n_null")}, flush=True)
    ps = pd.DataFrame(rows)
    # regression check: field fractions reproduce the published S6F / 6E values
    ref = pd.read_csv(f"{B}/threshold_sensitivity/mmp9_threshold_variants_per_sample.csv")
    ref = ref[(ref.variant == "common_LODO") & (ref.q == Q) & (ref.group == "healthy")].set_index("section").frac_field
    h = ps[ps.dataset == ts.H].set_index("section").frac_field
    assert np.allclose(h.loc[ref.index], ref), "healthy LODO fields do not reproduce"
    o = ps[ps.dataset != ts.H].set_index(["dataset", "section"]).frac_field
    fr = pd.read_csv(f"{B}/tables/fields_per_section.csv"); fr = fr[fr.q == Q].set_index(["dataset", "section"])
    assert np.allclose(o, fr.loc[o.index].frac_tissue_in_field), "cohort 1/2 fields do not reproduce"
    ps.to_csv(f"{HERE}/per_section.csv", index=False)
    pd.concat([n for n in nulls if n is not None]).to_parquet(f"{HERE}/null_draws.parquet")
    gt = group_tests(ps)
    gt.to_csv(f"{HERE}/group_tests.csv", index=False)
    pd.set_option("display.width", 250)
    print(gt.round(4).to_string())

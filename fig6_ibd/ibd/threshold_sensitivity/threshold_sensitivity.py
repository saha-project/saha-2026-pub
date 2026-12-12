"""Threshold sensitivity of the cohort 1 vs healthy-reference MMP9 / IFN-gamma test.

Naming: cohort 1 = SAHA Crohn's ileum, CosMx 6K (cache C1_CosMx6K, 8 samples / 6 patients);
healthy reference = SAHA healthy ileum, CosMx 1K (cache SAHA_H_CosMx1K, 12 sections / 4 donors);
I0400 = the cohort 2 healthy block on CosMx 6K (cache C2_CosMx6K, section cosmx_c1_1).

Two statistics per sample, both adjusted for pan-immune + 7 cell-type densities (pan+composition),
both with the same density-preserving null (IFN-gamma gene counts permuted across cells, positions
kept, N_PERM permutations), z = (r - null mean) / null sd:
  * continuous: partial r of the MMP9 field with the smoothed IFN-gamma composite. This is the
    Figure 6F statistic and uses NO threshold; recomputed here as a regression check.
  * field:      partial r of the MMP9 field with the binary IFN-gamma field (score > threshold,
    8-connected components >= 4 px) - the thresholded field the editor's question is about. In
    every permutation the permuted score map is re-thresholded with the same threshold.
Score, grid, smoothing, tissue mask and component rule are those of B_ibd/scripts/04_fields_and_niche.py.

Threshold variants (x percentile 90 / 95 / 97.5):
  published  : cohort 1 = 16-gene score vs I0400 16-gene percentile; healthy = 9-gene score vs
               pooled healthy (in-sample). The asymmetric definition used in Fig 6E.
  common_H   : both 9-gene score vs the pooled healthy-reference percentile (all 12 sections).
  common_LODO: both 9-gene; cohort 1 vs pooled healthy (4 donors); each healthy donor vs the
               other 3 donors' pooled sections (out-of-sample for every sample).
  common_I0400: both 9-gene score vs the I0400 CosMx 6K 9-gene percentile.
  own_cohort : both 9-gene; each group vs its own pooled percentile (cohort 1 on its 8 samples,
               healthy on its 12 sections). Equal field prevalence by construction, no cross-panel
               count comparison (CosMx 1K vs 6K counts are not on one scale).
  own_cohort_LOO: as own_cohort, but each sample vs the other patients / donors of its own group.
Outputs (this folder): mmp9_threshold_variants.csv (one row per variant),
mmp9_threshold_variants_per_sample.csv (long), run.log
"""
from __future__ import annotations
import os, sys, zlib, time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
import pandas as pd
from scipy import ndimage, stats

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(HERE)
sys.path.insert(0, f"{B}/scripts")
import ifng_core as core

N_PERM = int(os.environ.get("TS_NPERM", 1000))
QS = (0.90, 0.95, 0.975)
MIN_PX = 4
FULL, SHARED = core.GENESETS["full"]["IFNG"], core.GENESETS["shared1k"]["IFNG"]
C1, H, REF = "C1_CosMx6K", "SAHA_H_CosMx1K", "C2_CosMx6K"


def score(S, genes):
    return S.field(genes)[S.mask] / np.maximum(S.density[S.mask], 1e-9)


def field_vec(S, s, t):
    """Binary field on tissue pixels: s > t, 8-connected components >= MIN_PX (as in 04)."""
    fm = np.zeros(S.shape, bool)
    fm[S.mask] = s > t
    lab, n = ndimage.label(fm, structure=np.ones((3, 3)))
    if n == 0:
        return np.zeros(S.mask.sum())
    keep = np.r_[False, np.bincount(lab.ravel())[1:] >= MIN_PX]
    return keep[lab][S.mask].astype(float)


def zscore(r, null):
    null = np.asarray([v for v in null if np.isfinite(v)])
    if not np.isfinite(r) or null.size < 5 or null.std() == 0:
        return np.nan, null.size
    return (r - null.mean()) / null.std(), null.size


def job(args):
    """args: (dataset, section, {gene-set name: [(variant, q, threshold), ...]})"""
    ds, sec, plan = args
    sub = pd.read_parquet(f"{B}/cache/{ds}.parquet")
    sub = sub[sub.section == sec]
    S = core.Section(sub, f"threshold_sensitivity|{ds}|{sec}")
    m = S.mask
    Q = core.basis([S.field(core.PAN)[m]] + S.ct_fields(core.CT_COVARS))
    a = core.resid(S.field(["MMP9"])[m], Q)
    dens = np.maximum(S.density[m], 1e-9)
    rows = []
    for gs, items in plan.items():
        genes = FULL if gs == "full" else SHARED
        comp = S.field(genes)[m]
        perms = [p for p in S.perm_fields(genes, n=N_PERM)]  # smoothed composites on tissue px
        if gs == "shared":  # threshold-free statistic (Fig 6F)
            r = core.corr_res(a, core.resid(comp, Q))
            z, k = zscore(r, [core.corr_res(a, core.resid(p, Q)) for p in perms])
            rows.append(dict(variant="continuous", q=np.nan, threshold=np.nan, frac_field=np.nan,
                             r=r, z=z, n_null=k))
        s, ps = comp / dens, [p / dens for p in perms]
        for variant, q, t in items:
            f = field_vec(S, s, t)
            r = core.corr_res(a, core.resid(f, Q)) if f.any() else np.nan
            z, k = zscore(r, [core.corr_res(a, core.resid(fp, Q)) if fp.any() else np.nan
                              for fp in (field_vec(S, p, t) for p in ps)])
            rows.append(dict(variant=variant, q=q, threshold=t, frac_field=f.mean(), r=r, z=z, n_null=k,
                             null_median_frac_field=float(np.median([fp.mean() for fp in
                                                                     (field_vec(S, p, t) for p in ps[:50])]))))
    meta = dict(dataset=ds, group="cohort1" if ds == C1 else "healthy", section=sec,
                patient=sub.patient.iloc[0], n_pixels=int(m.sum()), n_cells=S.n_cells)
    return [dict(meta, **r) for r in rows]


def pooled_scores(ds, genes, sections=None):
    d = pd.read_parquet(f"{B}/cache/{ds}.parquet")
    out = {}
    for sec, sub in d.groupby("section", sort=False):
        if sections is None or sec in sections:
            S = core.Section(sub, sec)
            out[sec] = (sub.patient.iloc[0], score(S, genes))
    return out


def thresholds():
    hs = pooled_scores(H, SHARED)
    cs = pooled_scores(C1, SHARED)
    i9 = pooled_scores(REF, SHARED, ["cosmx_c1_1"])["cosmx_c1_1"][1]
    i16 = pooled_scores(REF, FULL, ["cosmx_c1_1"])["cosmx_c1_1"][1]
    hpool = np.concatenate([v for _, v in hs.values()])
    donors = sorted({p for p, _ in hs.values()})
    T = {}
    for q in QS:
        T[("published", q, C1)] = ("full", np.quantile(i16, q))
        T[("published", q, H)] = ("shared", np.quantile(hpool, q))
        T[("common_H", q, C1)] = T[("common_H", q, H)] = ("shared", np.quantile(hpool, q))
        T[("common_LODO", q, C1)] = ("shared", np.quantile(hpool, q))
        for d in donors:
            T[("common_LODO", q, d)] = ("shared", np.quantile(
                np.concatenate([v for p, v in hs.values() if p != d]), q))
        T[("common_I0400", q, C1)] = T[("common_I0400", q, H)] = ("shared", np.quantile(i9, q))
        for grp, sc in ((C1, cs), (H, hs)):
            T[("own_cohort", q, grp)] = ("shared", np.quantile(np.concatenate([v for _, v in sc.values()]), q))
            for d in {p for p, _ in sc.values()}:
                T[("own_cohort_LOO", q, d)] = ("shared", np.quantile(
                    np.concatenate([v for p, v in sc.values() if p != d]), q))
    return T, {sec: p for sec, (p, _) in hs.items()}, {sec: p for sec, (p, _) in cs.items()}


def bh(p):
    p = np.asarray(p, float); out = np.full_like(p, np.nan); ok = np.isfinite(p)
    out[ok] = stats.false_discovery_control(p[ok])
    return out


def summarize(long):
    rows = []
    order = ["continuous"] + [f"{v}_q{q}" for v in ("published", "common_H", "common_LODO", "common_I0400",
                                                          "own_cohort", "own_cohort_LOO")
                              for q in QS]
    long = long.assign(vkey=np.where(long.variant == "continuous", "continuous",
                                     long.variant + "_q" + long.q.astype(str)))
    for vk in order:
        g = long[long.vkey == vk]
        c, h = g[g.group == "cohort1"].dropna(subset=["z"]), g[g.group == "healthy"].dropna(subset=["z"])
        cp, hp = c.groupby("patient").z.mean(), h.groupby("patient").z.mean()
        row = dict(variant=vk, n_c1_samples=len(c), n_h_sections=len(h), n_c1_patients=len(cp),
                   n_h_donors=len(hp),
                   c1_median_z=c.z.median(), h_median_z=h.z.median(),
                   c1_stouffer=core.stouffer(c.z), h_stouffer=core.stouffer(h.z),
                   c1_median_frac_field=g[g.group == "cohort1"].frac_field.median(),
                   h_median_frac_field=g[g.group == "healthy"].frac_field.median(),
                   h_sections_no_field=int((g[g.group == "healthy"].frac_field == 0).sum()),
                   c1_samples_no_field=int((g[g.group == "cohort1"].frac_field == 0).sum()),
                   median_n_null=g.n_null.median(),
                   p_samples=stats.mannwhitneyu(c.z, h.z).pvalue if len(c) and len(h) else np.nan,
                   p_patients=stats.mannwhitneyu(cp, hp).pvalue if len(cp) and len(hp) else np.nan,
                   c1_patient_median_z=cp.median(), h_donor_median_z=hp.median())
        for _, r in g.sort_values(["group", "section"]).iterrows():
            row[f"z_{r.section}"] = r.z
        rows.append(row)
    out = pd.DataFrame(rows)
    out.insert(out.columns.get_loc("p_patients") + 1, "q_samples_bh", bh(out.p_samples))
    out.insert(out.columns.get_loc("q_samples_bh") + 1, "q_patients_bh", bh(out.p_patients))
    return out


if __name__ == "__main__":
    t0 = time.time()
    T, h_donor, c_pat = thresholds()
    assert not set(h_donor.values()) & set(c_pat.values())
    for k, v in sorted(T.items(), key=str):
        print("threshold", k, v[0], round(float(v[1]), 4), flush=True)
    jobs = []
    for sec, pat in c_pat.items():
        plan = {"shared": [], "full": []}
        for (v, q, who), (gs, t) in T.items():
            if who == C1 or who == pat:
                plan[gs].append((v, q, t))
        jobs.append((C1, sec, plan))
    for sec, donor in h_donor.items():
        plan = {"shared": []}
        for (v, q, who), (gs, t) in T.items():
            if who == H or who == donor:
                plan[gs].append((v, q, t))
        jobs.append((H, sec, plan))
    out = []
    with ProcessPoolExecutor(6, mp_context=mp.get_context("spawn")) as ex:
        for rows in ex.map(job, jobs, chunksize=1):
            out += rows
            print(f"  {rows[0]['section']} done {time.time()-t0:.0f}s", flush=True)
    long = pd.DataFrame(out)
    long.to_csv(f"{HERE}/mmp9_threshold_variants_per_sample.csv", index=False)
    summ = summarize(long)
    summ.to_csv(f"{HERE}/mmp9_threshold_variants.csv", index=False)
    pd.set_option("display.width", 250)
    print(summ.iloc[:, :20].round(4).to_string(index=False))
    # regression check vs the published Fig 6F statistic (perm1000, independent permutation stream)
    pub = pd.read_csv(f"{B}/tables/field_axes_per_section_perm1000.csv")
    pub = pub[(pub.anchor == "MMP9") & (pub.geneset == "shared1k") & (pub.covars == "pan+composition")
              & (pub.subset == "all") & pub.dataset.isin([C1, H])].set_index("section").z_partial
    mine = long[long.variant == "continuous"].set_index("section").z
    dz = (mine - pub.reindex(mine.index)).abs()
    print("continuous z vs published: max |dz| =", round(dz.max(), 3), " r =",
          round(np.corrcoef(mine, pub.reindex(mine.index))[0, 1], 4))
    assert np.corrcoef(mine, pub.reindex(mine.index))[0, 1] > 0.98, "continuous z does not reproduce Fig 6F"
    print(f"done {time.time()-t0:.0f}s")

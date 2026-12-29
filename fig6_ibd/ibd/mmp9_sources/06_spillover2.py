"""Density test: does the 6F MMP9 (and S6A crypt-niche) association with the local IFN-gamma score survive a
transcript-density covariate, and does it exceed detection-matched control genes?

Per section, same pipeline as 6F (25 um grid, 75 um Gaussian, shared 9 IFN-gamma genes, 1,000 permutations of
IFN-gamma counts across cells with the 6F seed key f"{ds}|all|{sec}", so v0 reproduces the 6F table exactly).
Covariate variants:
  v0  pan-immune + 7 cell-type densities (= 6F)
  v1  v0 + log1p(smoothed nCount)                        (total transcripts per pixel)
  v2  v0 + log1p(smoothed nCount - IFN-gamma score genes - tested gene(s))   (no circularity)
Anchors: MMP9; 10 MMP9 control genes (1-5 primary, 6-10 sensitivity; 03_control_genes.py); CRYPT (BMP2+BMP4+RSPO3,
S6A shared set); 20 detection-matched control 3-gene sets (05_spillover2_inputs.py). All log-normalised as in 6F.
Also per section (item 4): Pearson r of the smoothed IFN-gamma composite with smoothed nCount over tissue pixels,
of the IFN-gamma score (composite / cell density) with nCount per cell (nCount / cell density), and the partial r of
the composite with log1p(smoothed nCount) given v0 covariates.
Outputs: spillover2_per_section.csv (long), spillover2_ifn_vs_density.csv, spillover2_summary.csv, spillover2_tests.csv
"""
from __future__ import annotations
import os, sys, time
os.environ.setdefault("B_NPERM", "1000")
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(HERE)
sys.path.insert(0, f"{B}/scripts")
import ifng_core as core

DS = ["C2_CosMx6K", "C2_Xenium5K", "C1_CosMx6K", "C2_CosMx1K", "SAHA_H_CosMx1K"]
GROUP = {"C1_CosMx6K": "cohort 1", "SAHA_H_CosMx1K": "healthy reference", "C2_CosMx6K": "cohort 2 CosMx 6K",
         "C2_Xenium5K": "cohort 2 Xenium 5K", "C2_CosMx1K": "cohort 2 CosMx 1K"}
CTRL = list(pd.read_csv(f"{HERE}/control_gene_choice.csv", index_col=0).index[1:11])
PRIMARY, SENS = CTRL[:5], CTRL[5:]
CRYPT = ["BMP2", "BMP4", "RSPO3"]
CS = pd.read_csv(f"{HERE}/spillover2_crypt_control_sets.csv")
CSETS = {r.set: [r.for_BMP2, r.for_BMP4, r.for_RSPO3] for r in CS.itertuples()}
ANCH = {"MMP9": ["MMP9"], **{g: [g] for g in CTRL}, "CRYPT": CRYPT, **CSETS}
GS = core.GENESETS["shared1k"]["IFNG"]


def job(args):
    ds, sec = args
    meta = pd.read_parquet(f"{B}/cache/{ds}.parquet", filters=[("section", "==", sec)])
    inp = pd.read_parquet(f"{HERE}/spillover2_inputs.parquet", filters=[("dataset", "==", ds)])
    inp = inp.set_index("cell").loc[meta.cell]
    sub = meta.reset_index(drop=True)
    S = core.Section(sub, f"{ds}|all|{sec}")
    if S.n_cells < 500 or S.mask.sum() < 200:
        return [], []
    m = S.mask
    sm = lambda w: core.smooth(core.raster(S.ix, S.iy, np.asarray(w, float), S.shape))
    covs0 = [S.field(core.PAN)[m]] + S.ct_fields(core.CT_COVARS)
    ifn = S.field(GS)[m]
    perms = np.column_stack(S.perm_fields(GS))  # identical stream to 6F (first draw on this rng)
    nc = inp.nCount.to_numpy(float)
    ld1 = np.log1p(sm(nc)[m])
    Q0, Q1 = core.basis(covs0), core.basis(covs0 + [ld1])
    rows = []
    for name, genes in ANCH.items():
        v = sum(inp[f"ln_{g}"].to_numpy(float) for g in genes)
        a = sm(v)[m]
        excl = nc - inp.raw_IFN9.to_numpy(float) - sum(inp[f"raw_{g}"].to_numpy(float) for g in genes)
        Q2 = core.basis(covs0 + [np.log1p(sm(np.maximum(excl, 0))[m])])
        for var, Q in (("v0", Q0), ("v1", Q1), ("v2", Q2)):
            ar, er = core.resid(a, Q), core.resid(ifn, Q)
            pr = perms - Q @ (Q.T @ perms)
            r = core.corr_res(ar, er)
            null = (ar @ pr) / (np.linalg.norm(ar) * np.linalg.norm(pr, axis=0))
            null = null[np.isfinite(null)]
            mu, sd = null.mean(), null.std()
            rows.append(dict(dataset=ds, group=GROUP[ds], section=sec, patient=sub.patient.iloc[0],
                             state=sub.state.iloc[0], anchor=name, variant=var, partial_r=r, null_mu=mu, null_sd=sd,
                             z=(r - mu) / sd if sd > 0 else np.nan, n_pixels=int(m.sum())))
    dens = S.density[m]
    q = dict(dataset=ds, group=GROUP[ds], section=sec, patient=sub.patient.iloc[0], state=sub.state.iloc[0],
             r_composite_vs_ncount=np.corrcoef(ifn, sm(nc)[m])[0, 1],
             r_composite_vs_celldensity=np.corrcoef(ifn, dens)[0, 1],
             r_score_vs_ncount_per_cell=np.corrcoef(ifn / np.maximum(dens, 1e-9), sm(nc)[m] / np.maximum(dens, 1e-9))[0, 1],
             partial_r_composite_vs_logncount_given_v0=core.corr_res(core.resid(ifn, Q0), core.resid(ld1, Q0)),
             r2_composite_on_v1_covariates=1 - np.sum(core.resid(ifn - ifn.mean(), Q1) ** 2) / np.sum((ifn - ifn.mean()) ** 2),
             r2_composite_on_v0_covariates=1 - np.sum(core.resid(ifn - ifn.mean(), Q0) ** 2) / np.sum((ifn - ifn.mean()) ** 2))
    return rows, [q]


def wx(x):
    x = pd.Series(x).dropna()
    return stats.wilcoxon(x).pvalue if len(x) >= 3 and (x != 0).any() else np.nan


if __name__ == "__main__":
    jobs = [(ds, s) for ds in DS for s in pd.read_parquet(f"{B}/cache/{ds}.parquet", columns=["section"]).section.unique()]
    t0, out, dq = time.time(), [], []
    with ProcessPoolExecutor(6, mp_context=mp.get_context("spawn")) as ex:
        for i, (rows, q) in enumerate(ex.map(job, jobs, chunksize=1)):
            out += rows; dq += q
            print(f"  {i + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    ps = pd.DataFrame(out); ps.to_csv(f"{HERE}/spillover2_per_section.csv", index=False)
    dq = pd.DataFrame(dq); dq.to_csv(f"{HERE}/spillover2_ifn_vs_density.csv", index=False)
    # regression check: v0 MMP9 and CRYPT reproduce the (rebuilt) 6F table
    ref = pd.read_csv(f"{B}/tables/field_axes_per_section_perm1000.csv")
    ref = ref[(ref.subset == "all") & (ref.geneset == "shared1k") & (ref.covars == "pan+composition")]
    for anc in ("MMP9", "CRYPT"):
        j = ps[(ps.anchor == anc) & (ps.variant == "v0")].merge(ref[ref.anchor == anc], on=["dataset", "section"])
        print(f"6F check {anc} (n={len(j)}): max |r diff| {np.abs(j.partial_r - j.partial_r_real).max():.1e}, "
              f"max |z diff| {np.abs(j.z - j.z_partial).max():.1e}")
        assert len(j) == 44 and np.allclose(j.partial_r, j.partial_r_real, atol=1e-8)
    idx = ["group", "dataset", "section", "patient", "state", "variant"]
    R = ps.pivot_table(index=idx, columns="anchor", values="partial_r")
    Z = ps.pivot_table(index=idx, columns="anchor", values="z")
    w = pd.DataFrame(index=R.index)
    for k, lab in (("MMP9", "MMP9"), ("CRYPT", "CRYPT")):
        w[f"r_{lab}"], w[f"z_{lab}"] = R[k], Z[k]
    w["r_ctrl_med"], w["z_ctrl_med"] = R[PRIMARY].median(1), Z[PRIMARY].median(1)
    w["r_ctrlsens_med"], w["z_ctrlsens_med"] = R[SENS].median(1), Z[SENS].median(1)
    w["r_MMP9_minus_ctrl"], w["z_MMP9_minus_ctrl"] = w.r_MMP9 - w.r_ctrl_med, w.z_MMP9 - w.z_ctrl_med
    w["r_MMP9_minus_ctrlsens"] = w.r_MMP9 - w.r_ctrlsens_med
    w["MMP9_above_all5"] = R[PRIMARY].lt(R["MMP9"], axis=0).all(1)
    cs = list(CSETS)
    w["r_cset_med"], w["z_cset_med"] = R[cs].median(1), Z[cs].median(1)
    w["r_CRYPT_minus_cset"], w["z_CRYPT_minus_cset"] = w.r_CRYPT - w.r_cset_med, w.z_CRYPT - w.z_cset_med
    w["CRYPT_pct_vs_csets"] = R[cs].lt(R["CRYPT"], axis=0).mean(1)  # fraction of 20 control sets below CRYPT
    w["CRYPT_above_all20"] = w.CRYPT_pct_vs_csets == 1
    w = w.reset_index(); w.to_csv(f"{HERE}/spillover2_sections_wide.csv", index=False)
    summ = w.groupby(["variant", "group"]).agg(
        n=("section", "size"), r_MMP9=("r_MMP9", "median"), z_MMP9=("z_MMP9", "median"),
        n_z_MMP9_pos=("z_MMP9", lambda v: int((v > 0).sum())), r_ctrl=("r_ctrl_med", "median"), z_ctrl=("z_ctrl_med", "median"),
        r_MMP9_minus_ctrl=("r_MMP9_minus_ctrl", "median"), n_MMP9_gt_ctrl=("r_MMP9_minus_ctrl", lambda v: int((v > 0).sum())),
        n_MMP9_above_all5=("MMP9_above_all5", "sum"),
        r_CRYPT=("r_CRYPT", "median"), z_CRYPT=("z_CRYPT", "median"), n_z_CRYPT_pos=("z_CRYPT", lambda v: int((v > 0).sum())),
        r_cset=("r_cset_med", "median"), r_CRYPT_minus_cset=("r_CRYPT_minus_cset", "median"),
        n_CRYPT_gt_cset=("r_CRYPT_minus_cset", lambda v: int((v > 0).sum())),
        CRYPT_pct_med=("CRYPT_pct_vs_csets", "median"), n_CRYPT_above_all20=("CRYPT_above_all20", "sum"))
    summ["stouffer_MMP9"] = w.groupby(["variant", "group"]).z_MMP9.apply(core.stouffer)
    summ["stouffer_CRYPT"] = w.groupby(["variant", "group"]).z_CRYPT.apply(core.stouffer)
    summ.to_csv(f"{HERE}/spillover2_summary.csv")
    tests = []
    for (var, g), d in w.groupby(["variant", "group"]):
        pt = d.groupby(["patient", "state"]).mean(numeric_only=True)
        for col in ["r_MMP9", "z_MMP9", "r_ctrl_med", "r_MMP9_minus_ctrl", "z_MMP9_minus_ctrl", "r_MMP9_minus_ctrlsens",
                    "r_CRYPT", "z_CRYPT", "r_cset_med", "r_CRYPT_minus_cset", "z_CRYPT_minus_cset"]:
            tests.append(dict(variant=var, group=g, stat=col, n_sections=len(d), median=d[col].median(),
                              n_pos=int((d[col] > 0).sum()), p_sections=wx(d[col]), n_patients=len(pt), p_patients=wx(pt[col])))
    tests = pd.DataFrame(tests); tests.to_csv(f"{HERE}/spillover2_tests.csv", index=False)
    pd.set_option("display.width", 300); pd.set_option("display.max_rows", 400); pd.set_option("display.max_columns", 40)
    print(summ.round(3).to_string())
    print(tests.round(4).to_string(index=False))
    print(dq.groupby("group").median(numeric_only=True).round(3).to_string())

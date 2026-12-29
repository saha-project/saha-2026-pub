"""Does the Fig 6F MMP9 ~ IFN-gamma partial r survive a spillover / ambient control?

Same pipeline as scripts/02_field_stats.py for 6F: shared 9-gene IFN-gamma composite, covariates pan-immune + 7
cell-type densities, 1,000 permutations of IFN-gamma gene counts across cells (positions kept), same seed key
(f"{ds}|all|{sec}") so the permuted fields are identical to the 6F run. Anchors per section:
  MMP9           all cells (regression check vs tables/field_axes_per_section_perm1000.csv; not for C2 1K, see below)
  MMP9_myeloid   MMP9 counted only in ct_major == Myeloid cells
  MMP9_nonmyeloid MMP9 counted only in all other cells
  CTRL genes     5 primary controls + 5 sensitivity controls from 03_control_genes.py (rule fixed beforehand)
  MMP9 - control: MMP9 partial r (z) minus the median of the 5 primary control partial r (z) in the same section.
Run on the rebuilt cache (gene-shift bug fixed).
Outputs: spillover_per_section.csv, spillover_summary.csv, spillover_tests.csv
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
CH = pd.read_csv(f"{HERE}/control_gene_choice.csv", index_col=0)
CTRL = list(CH.index[1:11])  # row 0 is MMP9; 1-5 primary, 6-10 sensitivity
PRIMARY, SENS = CTRL[:5], CTRL[5:]


def load(ds):
    p = f"{B}/cache/{ds}.parquet"
    d = pd.read_parquet(p)
    c = pd.read_parquet(f"{HERE}/control_lognorm.parquet", filters=[("dataset", "==", ds)])
    assert (c.cell.to_numpy() == d.cell.to_numpy()).all()
    for g in CTRL:
        d[f"ctrl_{g}"] = c[g].to_numpy()
    return d


def job(args):
    ds, sec = args
    d = load(ds)
    sub = d[d.section == sec].reset_index(drop=True)
    S = core.Section(sub, f"{ds}|all|{sec}")
    if S.n_cells < 500 or S.mask.sum() < 200:
        return []
    m = S.mask
    Q = core.basis([S.field(core.PAN)[m]] + S.ct_fields(core.CT_COVARS))
    gs = core.GENESETS["shared1k"]["IFNG"]
    eff = core.resid(S.field(gs)[m], Q)
    perms = [core.resid(p, Q) for p in S.perm_fields(gs)]
    my = (sub.ct_major.astype(str) == "Myeloid").to_numpy()
    mm = sub.MMP9.to_numpy(float)
    w = {"MMP9": mm, "MMP9_myeloid": mm * my, "MMP9_nonmyeloid": mm * ~my}
    w.update({g: sub[f"ctrl_{g}"].to_numpy(float) for g in CTRL})
    rows = []
    for name, v in w.items():
        a = core.resid(core.smooth(core.raster(S.ix, S.iy, v, S.shape))[m], Q)
        r = core.corr_res(a, eff)
        null = np.array([core.corr_res(a, p) for p in perms]); null = null[np.isfinite(null)]
        mu, sd = (null.mean(), null.std()) if null.size >= 5 else (np.nan, np.nan)
        rows.append(dict(dataset=ds, group=GROUP[ds], section=sec, patient=sub.patient.iloc[0], state=sub.state.iloc[0],
                         anchor=name, partial_r=r, null_mu=mu, null_sd=sd,
                         z=(r - mu) / sd if sd and sd > 0 else np.nan, n_pixels=int(m.sum()),
                         det_rate=float((v > 0).mean())))
    return rows


def wx(x):
    x = pd.Series(x).dropna()
    return stats.wilcoxon(x).pvalue if len(x) >= 3 and (x != 0).any() else np.nan


if __name__ == "__main__":
    jobs = [(ds, s) for ds in DS for s in pd.read_parquet(f"{B}/cache/{ds}.parquet", columns=["section"]).section.unique()]
    t0, out = time.time(), []
    with ProcessPoolExecutor(10, mp_context=mp.get_context("spawn")) as ex:
        for i, rows in enumerate(ex.map(job, jobs, chunksize=1)):
            out += rows
            print(f"  {i + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    ps = pd.DataFrame(out)
    # regression check against the 6F table (all but C2 1K)
    ref = pd.read_csv(f"{B}/tables/field_axes_per_section_perm1000.csv")
    ref = ref[(ref.anchor == "MMP9") & (ref.subset == "all") & (ref.geneset == "shared1k") &
              (ref.covars == "pan+composition")].set_index(["dataset", "section"])
    mine = ps[ps.anchor == "MMP9"].set_index(["dataset", "section"])
    j = mine.join(ref[["partial_r_real", "z_partial"]], how="inner")
    print(f"6F check (n={len(j)}): max |r diff| {np.abs(j.partial_r - j.partial_r_real).max():.2e}, "
          f"max |z diff| {np.abs(j.z - j.z_partial).max():.2e}")
    assert np.allclose(j.partial_r, j.partial_r_real, atol=1e-8)
    # per-section MMP9 minus control
    wide_r = ps.pivot_table(index=["group", "dataset", "section", "patient", "state"], columns="anchor", values="partial_r")
    wide_z = ps.pivot_table(index=["group", "dataset", "section", "patient", "state"], columns="anchor", values="z")
    sec = pd.DataFrame(index=wide_r.index)
    for k in ("MMP9", "MMP9_myeloid", "MMP9_nonmyeloid"):
        sec[f"r_{k}"], sec[f"z_{k}"] = wide_r[k], wide_z[k]
    for lab, genes in (("ctrl", PRIMARY), ("ctrlsens", SENS)):
        sec[f"r_{lab}_med"], sec[f"z_{lab}_med"] = wide_r[genes].median(1), wide_z[genes].median(1)
        sec[f"r_MMP9_minus_{lab}"] = sec.r_MMP9 - sec[f"r_{lab}_med"]
        sec[f"z_MMP9_minus_{lab}"] = sec.z_MMP9 - sec[f"z_{lab}_med"]
        sec[f"MMP9_rank_vs_{lab}"] = (wide_r[genes].lt(wide_r["MMP9"], axis=0)).sum(1)  # controls below MMP9 (0-5)
    sec = sec.reset_index()
    ps.to_csv(f"{HERE}/spillover_per_section.csv", index=False)
    sec.to_csv(f"{HERE}/spillover_sections_wide.csv", index=False)
    # summaries
    rows = []
    for g, d in ps.groupby(["group", "anchor"]):
        rows.append(dict(group=g[0], anchor=g[1], n=len(d), median_r=d.partial_r.median(), median_z=d.z.median(),
                         n_z_pos=int((d.z > 0).sum()), n_z_gt_196=int((d.z > 1.96).sum()), stouffer=core.stouffer(d.z),
                         det_rate=d.det_rate.median()))
    summ = pd.DataFrame(rows)
    summ.to_csv(f"{HERE}/spillover_summary.csv", index=False)
    tests = []
    for g, d in sec.groupby("group"):
        pt = d.groupby(["patient", "state"]).mean(numeric_only=True)
        for col in ["r_MMP9", "r_MMP9_myeloid", "r_MMP9_nonmyeloid", "r_ctrl_med", "r_ctrlsens_med",
                    "z_MMP9", "z_MMP9_myeloid", "z_MMP9_nonmyeloid", "z_ctrl_med",
                    "r_MMP9_minus_ctrl", "z_MMP9_minus_ctrl", "r_MMP9_minus_ctrlsens", "z_MMP9_minus_ctrlsens"]:
            tests.append(dict(group=g, stat=col, n_sections=len(d), median=d[col].median(), n_pos=int((d[col] > 0).sum()),
                              p_sections=wx(d[col]), n_patients=len(pt), p_patients=wx(pt[col])))
        tests.append(dict(group=g, stat="MMP9 r above all 5 primary controls (sections)", n_sections=len(d),
                          n_pos=int((d.MMP9_rank_vs_ctrl == 5).sum()), median=d.MMP9_rank_vs_ctrl.median()))
    tests = pd.DataFrame(tests)
    tests.to_csv(f"{HERE}/spillover_tests.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    print(summ.round(3).to_string(index=False))
    print(tests.round(4).to_string(index=False))

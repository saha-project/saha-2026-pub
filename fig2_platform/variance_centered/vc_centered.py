"""Per-gene variance components before vs after per-gene platform centering (1K∩377 shared cores).

Same terms as scripts/02_analyze.py section 6 (sequential SS: organ, core|organ, platform, core x platform, residual=run).
2026-11-24: SS are exact drops in residual SS of nested least-squares fits (seq_ss/dummies from
../../N_optional/scripts/A_vc_patient.py), replacing statsmodels anova_lm(typ=1) on the rank-deficient design.
"Centered" = subtract, per gene, the mean log-CPM of each platform (the per-gene platform offset), then refit.
Inputs: ../source_data/{cohort}/1_measurements.csv, 1_shared_genes_1K_377.csv, ../extract/pb_*.parquet.
Usage: python vc_centered.py   (runs saha and dulai)
"""
import os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.dirname(HERE)
TERMS = ["organ", "core_within_organ", "platform", "core_x_platform", "residual_run"]


def lcpm(v):  # identical to 02_analyze.py
    return np.log1p(v / v.sum() * 1e6)


def dummies(*cols):  # from N_optional/scripts/A_vc_patient.py
    lab = pd.Series(["|".join(map(str, t)) for t in zip(*cols)])
    return pd.get_dummies(lab).values.astype(float)


def seq_ss(y, blocks):  # from N_optional/scripts/A_vc_patient.py: exact sequential SS via nested fits
    X = np.ones((len(y), 1)); rss_prev = ((y - y.mean()) ** 2).sum(); out = {}
    for name, B in blocks:
        X = np.hstack([X, B])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        rss = ((y - X @ beta) ** 2).sum()
        out[name] = max(rss_prev - rss, 0.0); rss_prev = rss
    out["residual_run"] = rss_prev
    return out


def fit(df, has_rep):
    B = [("organ", dummies(df.organ)), ("core_within_organ", dummies(df.donor_core)), ("platform", dummies(df.platform))]
    if has_rep:
        B.append(("core_x_platform", dummies(df.donor_core, df.platform)))
    return dict(core_x_platform=np.nan) | seq_ss(df.y.values, B)


def run(cohort):
    S = f"{D}/source_data/{cohort}"
    meas = pd.read_csv(f"{S}/1_measurements.csv")
    g = pd.read_csv(f"{S}/1_shared_genes_1K_377.csv").gene.tolist()
    mm = meas[meas.panel.isin(["1K", "377"])]
    both = mm.groupby("donor_core").panel.nunique().loc[lambda v: v == 2].index
    mm = mm[mm.donor_core.isin(both)].reset_index(drop=True)
    has_rep = (mm.groupby(["donor_core", "panel"]).size() > 1).any()
    pbs = {s: pd.read_parquet(f"{D}/extract/pb_{s}.parquet") for s in mm.sample_id.unique()}
    Y = pd.DataFrame(np.vstack([lcpm(pbs[s].loc[d, g].astype(float)).values for s, d in zip(mm.sample_id, mm.donor_core)]), columns=g)
    Yc = Y - Y.groupby(mm.platform.values).transform("mean")  # per-gene platform offset removed
    rows = []
    for gene in g:
        if Y[gene].std() == 0:
            continue
        base = mm[["donor_core", "platform", "organ"]]
        r = fit(base.assign(y=Y[gene].values), has_rep)
        c = fit(base.assign(y=Yc[gene].values), has_rep)
        tr, tc = np.nansum(list(r.values())), np.nansum(list(c.values()))
        row = dict(gene=gene, platform_offset_log=Y[gene][mm.platform == "xenium"].mean() - Y[gene][mm.platform == "cosmx"].mean(),
                   frac_total_var_removed=1 - tc / tr)
        for t in TERMS:
            row[f"raw_{t}"] = r[t] / tr
            row[f"centered_{t}"] = c[t] / tc
            row[f"centered_{t}_of_raw_total"] = c[t] / tr  # absolute: same denominator as raw
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(f"{HERE}/variance_components_raw_vs_centered_{cohort}.csv", index=False)

    # exact fit differs slightly from the anova_lm(typ=1) shares in 6_variance_components_per_gene.csv; report the gap
    old = pd.read_csv(f"{S}/6_variance_components_per_gene.csv").set_index("gene")
    chk = out.set_index("gene")[[f"raw_{t}" for t in TERMS]].set_axis(TERMS, axis=1)
    print(cohort, "max |exact - anova_lm| raw share:", (chk.loc[old.index] - old[TERMS]).abs().max().round(4).to_dict())

    summ = []
    for t in TERMS:
        summ.append(dict(cohort=cohort, term=t, n_genes=len(out), n_samples=mm.sample_id.nunique(), n_cores=len(both),
                         raw_mean=out[f"raw_{t}"].mean(), raw_median=out[f"raw_{t}"].median(),
                         centered_mean=out[f"centered_{t}"].mean(), centered_median=out[f"centered_{t}"].median(),
                         centered_of_raw_total_mean=out[f"centered_{t}_of_raw_total"].mean()))
    summ = pd.DataFrame(summ)
    bio = out.centered_organ + out.centered_core_within_organ
    extra = dict(cohort=cohort, n_genes=len(out),
                 raw_platform_gt50=(out.raw_platform > 0.5).sum(), centered_platform_gt50=(out.centered_platform > 0.5).sum(),
                 centered_platform_max=out.centered_platform.max(),
                 centered_bio_mean=bio.mean(), centered_bio_median=bio.median(),
                 centered_bio_gt50=(bio > 0.5).sum(),
                 centered_coreXplat_gt50=(out.centered_core_x_platform > 0.5).sum() if has_rep else np.nan,
                 frac_total_var_removed_mean=out.frac_total_var_removed.mean(),
                 frac_total_var_removed_median=out.frac_total_var_removed.median())
    return summ, extra


if __name__ == "__main__":
    res = [run(c) for c in ("saha", "dulai")]
    summ = pd.concat([r[0] for r in res]); summ.to_csv(f"{HERE}/variance_components_summary.csv", index=False)
    ext = pd.DataFrame([r[1] for r in res]); ext.to_csv(f"{HERE}/variance_components_summary_extra.csv", index=False)
    pd.set_option("display.width", 200)
    print(summ.round(3).to_string(index=False)); print(ext.round(3).T.to_string())

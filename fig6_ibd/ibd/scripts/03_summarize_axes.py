"""Aggregate per-section field z (02) into Stouffer Z per dataset x subset x gene set
x covariates x state x axis; add patient-level summaries, matched-anchor Z and the
C1-vs-SAHA-healthy comparison. Writes tables/axes_stouffer*.csv, tables/c1_vs_sahaH.csv
"""
import os, sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ifng_core import stouffer, boot_ci

B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = ["dataset", "subset", "geneset", "covars", "state"]


def bh(p):
    p = np.asarray(p, float); out = np.full_like(p, np.nan); ok = np.isfinite(p)
    if ok.sum():
        q = stats.false_discovery_control(p[ok]); out[ok] = q
    return out


def summarize(df):
    rows = []
    axes = df[df.kind.str.startswith("axis")]
    for key, g in axes.groupby(KEYS + ["anchor"]):
        z = g.z_partial.values
        lo, hi = boot_ci(z)
        Z = stouffer(z)
        pat = g.groupby("patient").z_partial.mean()
        mk = "matched_MYE" if key[-1] == "MMP9" else "matched_STROM"
        m = df[(df.kind == mk)]
        for k, v in zip(KEYS, key[:-1]):
            m = m[m[k] == v]
        m_sec = m.groupby("section").z_partial.mean()
        rows.append(dict(zip(KEYS + ["axis"], key), n_sections=len(z), n_patients=g.patient.nunique(),
                         stouffer_z=Z, ci_lo=lo, ci_hi=hi,
                         p_two_sided=2 * stats.norm.sf(abs(Z)) if np.isfinite(Z) else np.nan,
                         mean_partial_r=g.partial_r_real.mean(),
                         sections_pos=int((z > 1.96).sum()), sections_neg=int((z < -1.96).sum()),
                         patients_pos=int((pat > 0).sum()), patients_neg=int((pat < 0).sum()),
                         matched_anchor_stouffer_z=stouffer(m_sec.values),
                         per_section_z=";".join(f"{s}:{v:+.1f}" for s, v in zip(g.section, z))))
    out = pd.DataFrame(rows)
    out["axis"] = out["axis"].map({"MMP9": "MMP9 (recruitment)", "CRYPT": "Crypt niche (exclusion)"})
    out["q_bh_within_config"] = np.nan
    for _, idx in out.groupby(["subset", "geneset", "covars"]).groups.items():
        out.loc[idx, "q_bh_within_config"] = bh(out.loc[idx, "p_two_sided"])
    return out


def c1_vs_h(df):
    """C1 IBD vs SAHA healthy ileum, shared 1K gene set, per axis and covariates."""
    rows = []
    a = df[df.kind.str.startswith("axis") & (df.geneset == "shared1k")]
    h = a[(a.dataset == "SAHA_H_CosMx1K") & (a.subset == "all")]  # was pooling all+noSMC (each section twice)
    for subset in ["all", "nature"]:
        c = a[(a.dataset == "C1_CosMx6K") & (a.subset == subset)]
        for (cov, anc), cg in c.groupby(["covars", "anchor"]):
            hg = h[(h.covars == cov) & (h.anchor == anc)]
            for metric in ["z_partial", "partial_r_real"]:
                cp = cg.groupby("patient")[metric].mean(); hp = hg.groupby("patient")[metric].mean()
                rows.append(dict(C1_subset=subset, covars=cov, axis=anc, metric=metric,
                                 C1_section_mean=cg[metric].mean(), H_section_mean=hg[metric].mean(),
                                 C1_stouffer=stouffer(cg.z_partial) if metric == "z_partial" else np.nan,
                                 H_stouffer=stouffer(hg.z_partial) if metric == "z_partial" else np.nan,
                                 n_C1_sections=len(cg), n_H_sections=len(hg),
                                 n_C1_patients=len(cp), n_H_donors=len(hp),
                                 mwu_p_sections=stats.mannwhitneyu(cg[metric], hg[metric]).pvalue,
                                 mwu_p_patients=stats.mannwhitneyu(cp, hp).pvalue))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    for suf in ["", "_perm1000"]:
        df = pd.read_csv(f"{B}/tables/field_axes_per_section{suf}.csv")
        s = summarize(df)
        s.to_csv(f"{B}/tables/axes_stouffer{suf}.csv", index=False)
        c1_vs_h(df).to_csv(f"{B}/tables/c1_vs_sahaH{suf}.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    s = pd.read_csv(f"{B}/tables/axes_stouffer.csv")
    print(s[KEYS + ["axis", "n_sections", "n_patients", "stouffer_z", "ci_lo", "ci_hi", "mean_partial_r",
              "matched_anchor_stouffer_z"]].round(2).to_string(index=False))
    print(pd.read_csv(f"{B}/tables/c1_vs_sahaH.csv").round(3).to_string(index=False))

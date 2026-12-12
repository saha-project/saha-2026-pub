"""K1: LN vs gut plasma-cell isotype contrast, controlling for donor age (R2 M4).
Inputs (read-only): C_gc/tables/C2b_pc_isotype_per_donor_all_organs.csv (one row per donor core x PC mask),
saha-data-access/private/donors.registered.parquet (age_group only: pediatric/adult/elderly; no continuous age exists).
Outputs: K_quick/outputs/K1_*.csv (aggregated; per-donor age is registered-tier and is NOT written out)."""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import itertools
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(SAHA_DATA_DIR, "analysis")
OUT = ROOT / "K_quick/outputs"
DA = Path(f"{SAHA_DATA_DIR}/saha-data-access")

iso = pd.read_csv(ROOT / "C_gc/tables/C2b_pc_isotype_per_donor_all_organs.csv")
age = pd.read_parquet(DA / "private/donors.registered.parquet")[["donor_core", "age_group"]]
d = iso.merge(age, left_on="sample", right_on="donor_core", how="left")
d["age_group"] = d.age_group.fillna("nr")
d["gut"] = (d.organ != "LN").astype(int)


def perm_p(a, b):
    """Exact two-sided permutation p for difference in means (all relabelings)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    x = np.r_[a, b]; obs = abs(a.mean() - b.mean()); n = len(a)
    combs = list(itertools.combinations(range(len(x)), n))
    hits = sum(abs(x[list(c)].mean() - np.delete(x, list(c)).mean()) >= obs - 1e-12 for c in combs)
    return hits / len(combs)


METRICS = ["dom_IGHA1", "dom_IGHG1", "pos_IGHA1"]
rows = []
for mask in ["PC_marker", "PC_label"]:
    m = d[d["mask"] == mask]
    ln, ape = m[m.organ == "LN"], m[m.organ == "APE"]
    gut = m[m.gut == 1]
    sets = {
        "LN_all_vs_APE": (ln, ape),
        "LN_nonpediatric_vs_APE": (ln[ln.age_group != "pediatric"], ape),
        "LN_adult_only_vs_APE": (ln[ln.age_group == "adult"], ape),
        "LN_all_vs_gut": (ln, gut),
        "LN_nonpediatric_vs_gut": (ln[ln.age_group != "pediatric"], gut),
        "LN_pediatric_vs_LN_nonpediatric": (ln[ln.age_group == "pediatric"], ln[ln.age_group != "pediatric"]),
    }
    for met in METRICS:
        for name, (a, b) in sets.items():
            rows.append(dict(mask=mask, metric=met, contrast=name, n_a=len(a), n_b=len(b),
                             mean_a=a[met].mean(), mean_b=b[met].mean(),
                             min_a=a[met].min(), max_a=a[met].max(), min_b=b[met].min(), max_b=b[met].max(),
                             p_perm_exact=perm_p(a[met], b[met])))
        # donor-level OLS with age group covariate (donors with known age only)
        for label, sub in {"LN+APE": m[m.organ.isin(["LN", "APE"])], "LN+gut": m}.items():
            s = sub[sub.age_group != "nr"].copy()
            for f in [f"{met} ~ gut + C(age_group, Treatment('adult'))",
                      f"{met} ~ gut + C(age_group, Treatment('adult')) + np.log(median_lib)"]:
                fit = smf.ols(f, s).fit(cov_type="HC3")
                rows.append(dict(mask=mask, metric=met, contrast=f"OLS[{label}] {f.split('~')[1].strip()}",
                                 n_a=int((s.gut == 0).sum()), n_b=int((s.gut == 1).sum()),
                                 mean_a=np.nan, mean_b=np.nan, beta_gut=fit.params["gut"],
                                 ci_lo=fit.conf_int().loc["gut", 0], ci_hi=fit.conf_int().loc["gut", 1],
                                 p_ols_hc3=fit.pvalues["gut"],
                                 beta_pediatric=fit.params.get("C(age_group, Treatment('adult'))[T.pediatric]", np.nan),
                                 p_pediatric=fit.pvalues.get("C(age_group, Treatment('adult'))[T.pediatric]", np.nan)))

res = pd.DataFrame(rows)
res.to_csv(OUT / "K1_isotype_age_tests.csv", index=False)
# aggregated age composition actually used
d[d["mask"] == "PC_marker"].groupby(["organ", "age_group"]).size().rename("n_donors").to_csv(OUT / "K1_age_groups_used.csv")

if __name__ == "__main__":
    assert abs(perm_p([0, 0, 0], [1, 1, 1]) - 0.1) < 1e-9  # 2/20 relabelings are as extreme
    pd.set_option("display.width", 250)
    print(res[res["mask"] == "PC_marker"].round(3).to_string())

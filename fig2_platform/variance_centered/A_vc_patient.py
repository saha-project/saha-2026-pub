"""A. Fig 2B variance decomposition with a patient term (Referee 2 M3). Healthy reference, 121 shared genes, CosMx 1K vs Xenium 377.

Same inputs and lcpm/centering as D_platform/variance_centered/vc_centered.py. Sequential (type I) SS computed as drops in
residual SS of nested least-squares fits (robust to the nested/collinear dummies).
  published: organ -> core|organ -> platform -> core x platform -> residual (run)
  + patient: organ -> patient|organ -> core|patient -> platform -> patient x platform -> core x platform|patient x platform -> residual
Patient = release-manifest donor_id (same map as J_referee2/08_identity_patient.py).
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CR = os.path.dirname(os.path.dirname(HERE))
D = f"{CR}/D_platform"
OUT = f"{os.path.dirname(HERE)}/outputs"
MAN = f"{SAHA_DATA_DIR}/manuscript/tables/release_manifest/release_manifest.csv"


def lcpm(v):
    return np.log1p(v / v.sum() * 1e6)


def dummies(*cols):
    lab = pd.Series(["|".join(map(str, t)) for t in zip(*cols)])
    return pd.get_dummies(lab).values.astype(float)


def seq_ss(y, blocks):
    """blocks: list of (name, design matrix). Returns {name: SS} sequential, plus residual."""
    X = np.ones((len(y), 1)); rss_prev = ((y - y.mean()) ** 2).sum(); out = {}
    for name, B in blocks:
        X = np.hstack([X, B])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        rss = ((y - X @ beta) ** 2).sum()
        out[name] = max(rss_prev - rss, 0.0); rss_prev = rss
    out["residual_run"] = rss_prev
    return out


S = f"{D}/source_data/saha"
meas = pd.read_csv(f"{S}/1_measurements.csv")
genes = pd.read_csv(f"{S}/1_shared_genes_1K_377.csv").gene.tolist()
mm = meas[meas.panel.isin(["1K", "377"])]
both = mm.groupby("donor_core").panel.nunique().loc[lambda v: v == 2].index
mm = mm[mm.donor_core.isin(both)].reset_index(drop=True)
man = pd.read_csv(MAN)
mm["patient"] = mm.donor_core.map(man.drop_duplicates("unit_id").set_index("unit_id").donor_id)
assert mm.patient.notna().all()
pbs = {s: pd.read_parquet(f"{D}/extract/pb_{s}.parquet") for s in mm.sample_id.unique()}
Y = pd.DataFrame(np.vstack([lcpm(pbs[s].loc[d, genes].astype(float)).values for s, d in zip(mm.sample_id, mm.donor_core)]), columns=genes)
Yc = Y - Y.groupby(mm.platform.values).transform("mean")

o, p, c, pl = mm.organ, mm.patient, mm.donor_core, mm.platform
PUB = [("organ", dummies(o)), ("core_within_organ", dummies(c)), ("platform", dummies(pl)), ("core_x_platform", dummies(c, pl))]
PAT = [("organ", dummies(o)), ("patient_within_organ", dummies(p)), ("core_within_patient", dummies(c)), ("platform", dummies(pl)),
       ("patient_x_platform", dummies(p, pl)), ("core_x_platform", dummies(c, pl))]

rows = []
for g in genes:
    if Y[g].std() == 0:
        continue
    for ver, YY in [("raw", Y), ("calibrated", Yc)]:
        for model, B in [("published", PUB), ("patient", PAT)]:
            ss = seq_ss(YY[g].values, B); tot = sum(ss.values())
            rows.append(dict(gene=g, version=ver, model=model, **{k: v / tot for k, v in ss.items()}))
per = pd.DataFrame(rows)
per.to_csv(f"{OUT}/A_vc_patient_per_gene.csv", index=False)

# reproduction checks vs published / centered tables
old = pd.read_csv(f"{S}/6_variance_components_per_gene.csv").set_index("gene")
cen = pd.read_csv(f"{D}/variance_centered/variance_components_raw_vs_centered_saha.csv").set_index("gene")
TERMS = ["organ", "core_within_organ", "platform", "core_x_platform", "residual_run"]
r = per[(per.version == "raw") & (per.model == "published")].set_index("gene")
k = per[(per.version == "calibrated") & (per.model == "published")].set_index("gene")
# ponytail: published numbers came from statsmodels anova_lm(typ=1) on a rank-deficient design (organ + nested core dummies),
# whose QR "effects" leak a little SS between terms; nested-fit SS here is exact. Report the gap instead of asserting equality.
d_raw = (r.loc[old.index, TERMS] - old[TERMS]); d_cen = (k.loc[cen.index, TERMS] - cen[[f"centered_{t}" for t in TERMS]].values)
print("max |nested-fit - published| per-gene share, raw:", d_raw.abs().max().round(4).to_dict())
print("mean share, published raw:", old[TERMS].mean().round(4).to_dict())
print("mean share, nested-fit raw:", r[TERMS].mean().round(4).to_dict())
print("mean share, published centered:", cen[[f"centered_{t}" for t in TERMS]].mean().round(4).to_dict())
print("mean share, nested-fit centered:", k[TERMS].mean().round(4).to_dict())
pt = per[per.model == "patient"].set_index(["version", "gene"])
pu = per[per.model == "published"].set_index(["version", "gene"])
assert np.allclose(pt.patient_within_organ + pt.core_within_patient, pu.core_within_organ, atol=1e-8)
assert np.allclose(pt.patient_x_platform + pt.core_x_platform, pu.core_x_platform, atol=1e-8)

summ = per.drop(columns="gene").groupby(["version", "model"]).agg(["mean", "median"]).T
summ.to_csv(f"{OUT}/A_vc_patient_summary.csv")
pd.set_option("display.width", 200)
print(f"n_genes={per.gene.nunique()}, measurements={len(mm)}, cores={mm.donor_core.nunique()}, patients={mm.patient.nunique()}")
print(summ.round(3).to_string())

# Pancreas only: the one organ where patient != core (6 patients x 2 cores); elsewhere patient == core, so the split is a relabel.
pm = (mm.organ == "pancreas").values
q = mm[pm]
PANC = [("patient", dummies(q.patient)), ("core_within_patient", dummies(q.donor_core)), ("platform", dummies(q.platform)),
        ("patient_x_platform", dummies(q.patient, q.platform)), ("core_x_platform", dummies(q.donor_core, q.platform))]
pr = []
for g in genes:
    for ver, YY in [("raw", Y), ("calibrated", Yc)]:
        y = YY[g].values[pm]
        if y.std() == 0:
            continue
        ss = seq_ss(y, PANC); tot = sum(ss.values())
        pr.append(dict(gene=g, version=ver, **{k: v / tot for k, v in ss.items()}))
pr = pd.DataFrame(pr); pr.to_csv(f"{OUT}/A_vc_patient_pancreas_per_gene.csv", index=False)
ps = pr.drop(columns="gene").groupby("version").agg(["mean", "median"]).T
ps.to_csv(f"{OUT}/A_vc_patient_pancreas_summary.csv")
print(f"\nPancreas only: {q.patient.nunique()} patients, {q.donor_core.nunique()} cores, {len(q)} measurements, {pr.gene.nunique()} genes")
print(ps.round(3).to_string())

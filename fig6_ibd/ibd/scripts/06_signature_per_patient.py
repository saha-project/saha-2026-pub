"""P12: IBD signature scores, one point per patient (and per patient x platform).

Re-uses the preprint signature gene lists (IBD_cohort_comp/outputs/biology/
c1_ibd_signature_per_ct.csv) and the scoring step of _fig_ibd_signature_and_gimats.py
(sc.tl.score_genes, random_state=0, on adata_c1heavy_meta with CXCL8/MUC2 removed),
and its fit_mixedlm (score ~ state + (1|patient)). Two patient keys are reported:
  * patient_id as in the preprint script (C1 sections IBD_A1_*/A2_* each counted as a patient)
  * patient_true: C1 matched pre/post sections merged (patient_X, patient_Y; responder_labels.csv)
Plus a patient-level test on per-patient means (Welch t / Mann-Whitney).
Outputs: tables/signature_per_patient.csv, signature_mixedlm.csv, figures/P12_signature_per_patient.{png,pdf}
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import os, sys
import numpy as np
import pandas as pd
import anndata as ad
import scanpy as sc
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = f"{SAHA_DATA_DIR}/2025_SAHA/Analysis/IBD_cohort_comp"
sys.path.insert(0, SRC); sys.path.insert(0, f"{SRC}/scripts")
import config
from importlib import util
spec = util.spec_from_file_location("sigmod", f"{SRC}/scripts/_fig_ibd_signature_and_gimats.py")
sigmod = util.module_from_spec(spec); spec.loader.exec_module(sigmod)  # defs only (main() not called)

B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATES = ["C1 · Healthy", "C1 · UC Non-inflamed", "C1 · UC Inflamed", "C2 · IBD"]
LABEL = {"C1 · Healthy": "C2 H", "C1 · UC Non-inflamed": "C2 NI", "C1 · UC Inflamed": "C2 INF",
         "C2 · IBD": "C1 IBD"}  # code cohort names -> manuscript names

a = ad.read_h5ad(config.ADATA_META)
a = a[:, ~a.var_names.isin(config.EXCLUDED_GENES)].copy()
a.obs["state_group"] = a.obs.apply(sigmod._state_group, axis=1)
sig = pd.read_csv(f"{config.BIOLOGY_DIR}/c1_ibd_signature_per_ct.csv")
lab = pd.read_csv(f"{SAHA_DATA_DIR}/2025_SAHA/Analysis/IBD_Exploration/data/responder_labels.csv").set_index("section_id")
pt = a.obs["patient_id"].astype(str)
sec = a.obs["SAHA_Sample"].astype(str)
a.obs["patient_true"] = [lab.loc[s, "matched_patient"] if (s in lab.index and isinstance(lab.loc[s, "matched_patient"], str))
                         else p for p, s in zip(pt, sec)]

rows, coefs = [], []
for ct, g in sig.groupby("ct", sort=False):
    genes = [x for x in g.gene if x in a.var_names]
    if len(genes) < 5:
        continue
    col = f"sig_{ct.replace('/', '_')}"
    sc.tl.score_genes(a, gene_list=genes, score_name=col, random_state=0)
    m = (a.obs.ct_major.astype(str) == ct) & a.obs.state_group.notna()
    d = a.obs.loc[m, [col, "state_group", "patient_id", "patient_true", "platform"]].rename(columns={col: "score"})
    for key in ["patient_true", "patient_id"]:
        agg = d.groupby(["state_group", key, "platform"], observed=True).score.agg(["mean", "size"]).reset_index()
        agg = agg.rename(columns={key: "patient"}); agg["key"] = key; agg["ct"] = ct
        rows.append(agg)
        for ref, alt in sigmod.KEY_CONTRASTS:
            n_ref, n_alt, n_pat, beta, se, z, p = sigmod.fit_mixedlm(d, "score", "state_group", ref, alt, patient_col=key)
            pm = d[d.state_group.isin([ref, alt])].groupby([key, "state_group"], observed=True).score.mean().reset_index()
            x, y = pm[pm.state_group == ref].score, pm[pm.state_group == alt].score
            coefs.append(dict(ct=ct, patient_key=key, ref=LABEL[ref], alt=LABEL[alt], n_ref_cells=n_ref,
                              n_alt_cells=n_alt, n_ref_patients=len(x), n_alt_patients=len(y),
                              beta=beta, se=se, p_mixedlm=p,
                              p_welch_patient_means=stats.ttest_ind(x, y, equal_var=False).pvalue if min(len(x), len(y)) >= 2 else np.nan,
                              p_mwu_patient_means=stats.mannwhitneyu(x, y).pvalue if min(len(x), len(y)) >= 1 else np.nan))
per = pd.concat(rows); per["state"] = per.state_group.map(LABEL)
per.to_csv(f"{B}/tables/signature_per_patient.csv", index=False)
cf = pd.DataFrame(coefs)
for key, idx in cf.groupby("patient_key").groups.items():
    ok = cf.loc[idx, "p_mixedlm"].notna()
    cf.loc[ok[ok].index, "q_bh_mixedlm"] = stats.false_discovery_control(cf.loc[ok[ok].index, "p_mixedlm"])
cf.to_csv(f"{B}/tables/signature_mixedlm.csv", index=False)
pd.set_option("display.width", 250)
print(cf.round(4).to_string(index=False))

# ---- figure: one point per patient (x platform), patient_true key ----
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                     "pdf.fonttype": 42, "font.size": 8})
cols = {"C2 H": "#009E73", "C2 NI": "#56B4E9", "C2 INF": "#D55E00", "C1 IBD": "#9B2226"}
order = ["C2 H", "C2 NI", "C2 INF", "C1 IBD"]
p = per[per.key == "patient_true"]
cts = list(dict.fromkeys(p.ct))
fig, axes = plt.subplots(1, len(cts), figsize=(2.0 * len(cts), 2.8), sharey=False)
for ax, ct in zip(axes, cts):
    q = p[p.ct == ct]
    for i, s in enumerate(order):
        r = q[q.state == s]
        for _, rr in r.iterrows():
            ax.scatter(i + (0.12 if rr.platform == "xenium" else -0.12), rr["mean"], s=18,
                       color=cols[s], marker="s" if rr.platform == "xenium" else "o", edgecolor="k", lw=0.3)
        pm = r.groupby("patient")["mean"].mean()
        ax.hlines(pm.mean(), i - 0.3, i + 0.3, color="k", lw=1)
        ax.text(i, ax.get_ylim()[0] if False else np.nan, "")
    ns = [q[q.state == s].patient.nunique() for s in order]
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{s}\nn={n}" for s, n in zip(order, ns)], fontsize=6)
    ax.set_title(ct, fontsize=8)
axes[0].set_ylabel("mean IBD-signature score per patient\n(o CosMx, s Xenium)")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"{B}/figures/P12_signature_per_patient.{ext}", dpi=300)

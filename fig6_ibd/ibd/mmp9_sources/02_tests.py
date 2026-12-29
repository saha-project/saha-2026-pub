"""Summaries + tests for 01_mmp9_sources.py outputs. Units: sections and patients/donors (patient means within
state); never cells. Two-sided Mann-Whitney between groups; Wilcoxon signed-rank for paired within-section contrasts.
Outputs: a_summary.csv, a_summary_minor.csv, b_summary.csv, c_carrier.csv, c_tests.csv, d_summary.csv, e_summary.csv,
e_tests.csv (all printed to run.log).
"""
import os
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
C1, H = "cohort 1", "healthy reference"
CMP = [("C1 vs H", lambda d: d[d.group == C1], lambda d: d[d.group == H]),
       ("C2 1K inflamed vs non-inflamed", lambda d: d[(d.group == "cohort 2 CosMx 1K") & (d.state == "Inflamed")],
        lambda d: d[(d.group == "cohort 2 CosMx 1K") & (d.state == "Non-inflamed")])]


def mw(x, y):
    x, y = pd.Series(x).dropna(), pd.Series(y).dropna()
    p = stats.mannwhitneyu(x, y, alternative="two-sided").pvalue if len(x) >= 2 and len(y) >= 2 else np.nan
    return dict(n=f"{len(x)} vs {len(y)}", med_a=x.median(), med_b=y.median(), p=p)


def wx(x, y):
    d = (pd.Series(x) - pd.Series(y)).dropna()
    p = stats.wilcoxon(d).pvalue if len(d) >= 3 and (d != 0).any() else np.nan
    return dict(n=len(d), med_a=pd.Series(x)[d.index].median(), med_b=pd.Series(y)[d.index].median(),
                n_a_gt_b=int((d > 0).sum()), p=p)


def compare(df, cols, tag):
    rows = []
    for name, fa, fb in CMP:
        a, b = fa(df), fb(df)
        for c in cols:
            for unit, x, y in (("sections", a[c], b[c]),
                               ("patients", a.groupby("patient")[c].mean(), b.groupby("patient")[c].mean())):
                rows.append(dict(item=tag, comparison=name, stat=c, unit=unit, **mw(x, y)))
    return rows


def within(df, a_col, b_col, tag):
    rows = []
    for g, d in df.groupby("group"):
        for unit, dd in (("sections", d), ("patients", d.groupby(["patient", "state"])[[a_col, b_col]].mean())):
            rows.append(dict(item=tag, group=g, stat=f"{a_col} vs {b_col}", unit=unit, **wx(dd[a_col], dd[b_col])))
    return rows


# ---------------- 1a ----------------
a = pd.read_csv(f"{HERE}/a_celltype_regions.csv")
tot = a.groupby(["section", "level", "region"])[["n", "n_pos", "counts", "n_pos2"]].transform("sum")
a["share_pos"], a["share_counts"], a["share_pos2"] = a.n_pos / tot.n_pos, a.counts / tot.counts, a.n_pos2 / tot.n_pos2
a["share_cells"], a["rate_pos"] = a.n / tot.n, a.n_pos / a.n
key = ["group", "dataset", "section", "patient", "state", "label"]
w = a[a.level == "ct_major_g"].pivot_table(index=key, columns="region",
                                            values=["share_counts", "share_pos", "share_pos2", "share_cells", "rate_pos"])
w.columns = [f"{v}_{r}" for v, r in w.columns]
w = w.reset_index()
cols = [f"share_counts_{r}" for r in ("field_in", "field_out", "Q5", "Q1")] + \
       ["share_pos_Q5", "share_pos2_Q5", "share_cells_Q5", "rate_pos_Q5", "rate_pos_Q1"]
w["enrich_counts_Q5"] = w.share_counts_Q5 / w.share_cells_Q5  # MMP9 count share / cell share
cols.append("enrich_counts_Q5")
asum = w.groupby(["group", "label"])[cols].median()
asum.insert(0, "n_sections", w.groupby(["group", "label"]).size())
asum.to_csv(f"{HERE}/a_summary.csv")
print("=== 1a: per-section medians, ct_major_g (share of MMP9 counts / MMP9+ cells carried by each label) ===")
print(asum.round(3).to_string())
m = a[(a.level == "ct_minor") & (a.region.isin(["field_in", "Q5"]))]
msum = (m.groupby(["group", "region", "label"]).share_counts.median().rename("median_share_counts").reset_index()
        .sort_values(["group", "region", "median_share_counts"], ascending=[True, True, False]))
msum = msum.groupby(["group", "region"]).head(6)
msum.to_csv(f"{HERE}/a_summary_minor.csv", index=False)
print("=== 1a: finest labels, top 6 carriers of MMP9 counts (median share per section) ===")
print(msum.round(3).to_string(index=False))

# ---------------- 1b ----------------
b = pd.read_csv(f"{HERE}/b_decomposition.csv")
b["share_of_r"] = b.r_contrib / b.r_total
bsum = b.groupby(["group", "label"]).agg(n_sections=("section", "size"), r_total_med=("r_total", "median"),
                                         r_contrib_med=("r_contrib", "median"),
                                         n_contrib_pos=("r_contrib", lambda v: int((v > 0).sum())),
                                         share_of_r_med=("share_of_r", "median"),
                                         mmp9_share_med=("mmp9_lognorm_share", "median"))
bsum.to_csv(f"{HERE}/b_summary.csv")
print("=== 1b: decomposition of the Fig 6F partial r (r_contrib sums to r_total per section) ===")
print(bsum.round(3).to_string())

# ---------------- 1c ----------------
carrier = []
for (sec, grp, st), d in w.groupby(["section", "group", "state"]):
    row = dict(section=sec, group=grp, state=st)
    for c in ("share_counts_field_in", "share_counts_Q5", "share_pos2_Q5"):
        dd = d.dropna(subset=[c])
        row[f"top_{c}"] = dd.loc[dd[c].idxmax(), "label"] if len(dd) else None
    bb = b[b.section == sec]
    row["top_r_contrib"] = bb.loc[bb.r_contrib.idxmax(), "label"] if len(bb) else None
    carrier.append(row)
carrier = pd.DataFrame(carrier)
carrier.to_csv(f"{HERE}/c_carrier.csv", index=False)
print("=== 1c: main carrier per section (counts of sections) ===")
for c in [c for c in carrier.columns if c.startswith("top_")]:
    print(c); print(pd.crosstab([carrier.group, carrier.state], carrier[c]).to_string())
tests = []
for lab in ("Myeloid", "Epithelial", "Mesenchymal", "Gran-like", "B", "T/NK", "Endothelial"):
    ww = w[w.label == lab]
    tests += [dict(r, label=lab) for r in compare(ww, ["share_counts_Q5", "share_counts_field_in", "share_pos2_Q5",
                                                       "rate_pos_Q5"], "1c share")]
    bb = b[b.label == lab]
    tests += [dict(r, label=lab) for r in compare(bb, ["r_contrib", "share_of_r"], "1c decomposition")]
ct = pd.DataFrame(tests)
ct.to_csv(f"{HERE}/c_tests.csv", index=False)
print("=== 1c tests (two-sided Mann-Whitney) ===")
print(ct[ct.label.isin(["Myeloid", "Epithelial", "Mesenchymal", "Gran-like", "B"])].round(4).to_string(index=False))

# ---------------- 1d ----------------
d = pd.read_csv(f"{HERE}/d_myeloid_ifn_response.csv")
d["did"] = (d.resp_pos_Q5 - d.resp_neg_Q5) - (d.resp_pos_Q1 - d.resp_neg_Q1)
d["zero"] = 0.0
dt = within(d, "resp_pos_Q5", "resp_pos_Q1", "1d MMP9+ myeloid, top vs bottom quintile")
dt += within(d, "resp_neg_Q5", "resp_neg_Q1", "1d MMP9- myeloid, top vs bottom quintile")
dt += within(d, "resp_pos_Q5", "resp_neg_Q5", "1d top quintile, MMP9+ vs MMP9- myeloid")
dt += within(d, "did", "zero", "1d difference-in-differences")
dt += within(d, "ctrl_pos_Q5", "ctrl_neg_Q5", "1d CONTROL (stromal genes) top quintile, MMP9+ vs MMP9- myeloid")
dt += within(d, "ctrl_pos_Q5", "ctrl_pos_Q1", "1d CONTROL (stromal genes) MMP9+ myeloid, top vs bottom quintile")
dt += within(d, "mmp9pos_rate_Q5", "mmp9pos_rate_Q1", "1d MMP9+ rate in myeloid, top vs bottom")
dt = pd.DataFrame(dt)
dt.to_csv(f"{HERE}/d_summary.csv", index=False)
print("=== 1d: myeloid IFN-gamma response (region score from non-myeloid cells); Wilcoxon signed-rank ===")
print(dt.round(4).to_string(index=False))

# ---------------- 2 ----------------
e = pd.read_csv(f"{HERE}/e_layers.csv")
L = ["lymphoid", "mucosa", "submucosa/muscle"]
for k in L:
    e[f"enrich_top10_{k}"] = e[f"top10_{k}"] / e[f"tissue_{k}"]
    e[f"enrich_field_{k}"] = e[f"field_{k}"] / e[f"tissue_{k}"]
vals = [f"{p}_{k}" for p in ("tissue", "field", "top10", "enrich_top10") for k in L]
es = e.groupby(["source", "group"])[vals].median()
es.insert(0, "n_with_field", e.groupby(["source", "group"]).field_lymphoid.count())
es.insert(0, "n_sections", e.groupby(["source", "group"]).size())
es.to_csv(f"{HERE}/e_summary.csv")
print("=== 2: per-section medians of layer shares (tissue / field / top-decile score) ===")
print(es.round(3).to_string())
et = []
for src, ee in e.groupby("source"):
    et += [dict(r, source=src) for r in compare(ee, [f"{p}_{k}" for p in ("tissue", "top10", "enrich_top10", "field")
                                                     for k in ("lymphoid", "mucosa")], "2 layers")]
et = pd.DataFrame(et)
et.to_csv(f"{HERE}/e_tests.csv", index=False)
print("=== 2 tests (two-sided Mann-Whitney) ===")
print(et.round(4).to_string(index=False))
# within-group: is top-decile area enriched in lymphoid vs tissue share?
ew = []
for src in ("proxy_0.4", "UTAG"):
    for k in L:
        ew += [dict(r, source=src) for r in within(e[e.source == src], f"top10_{k}", f"tissue_{k}", "2 top10 vs tissue")]
ew = pd.DataFrame(ew)
ew.to_csv(f"{HERE}/e_within.csv", index=False)
print("=== 2 within-group: top-decile share vs tissue share (Wilcoxon signed-rank) ===")
print(ew.round(4).to_string(index=False))

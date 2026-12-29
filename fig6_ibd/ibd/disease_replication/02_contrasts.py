"""IBD-associated shifts in composition, lineage co-localization and niches: which replicate across cohorts and
platforms?

REPLICATION CRITERION (stated before any contrast was computed; coarse 5-lineage scheme, the only one defined for
cohort 1): a feature is REPLICATED if its effect has the same sign in
   C1  cohort 1 vs healthy reference (patients vs donors), AND
   C2a cohort 2 inflamed vs non-inflamed on CosMx 1K (blocks, tissue-centred), AND
   C2b the same contrast on Xenium 377 (same blocks, adjacent sections, Xenium's own labels),
and at least one of the three has BH q < 0.05 (BH over all features of that contrast, a+b+c together).
Secondary (fine 8-lineage scheme, cohort 2 only): C2-REPLICATED if same sign in C2a and C2b with >= 1 q < 0.05.
Supporting, not independent: cohort 2 ileum (CosMx 1K, all states) vs healthy reference ileum (CosMx 1K; shares the
healthy reference with C1); within-tissue C2a/C2b (ileum 2 vs 4, rectum 6 vs 4 blocks); paired C2 (4 patients with
both states; their inflamed and non-inflamed blocks are from different sites, 2 ileum-inflamed + 2 rectum-inflamed);
C2c cohort 2 CosMx 6K / Xenium 5K (4 rectum blocks: 1 healthy, 1 non-inflamed, 2 inflamed), descriptive.

Units: cohort 1 patients (sections averaged), healthy donors (3 runs averaged), cohort 2 blocks (one per patient x
site; a patient's two blocks differ in state or site). Tissue-centring for pooled C2a/C2b: each feature minus its
mean over that tissue's blocks (removes the ileum/rectum offset; 2/8 inflamed vs 4/8 non-inflamed blocks are ileum).
Features per unit: (a) CLR of lineage fractions (pseudocount 0.5 cells); (b) log2 O/E of neighbour pairs within
30 um (pair set to NaN in a section if either lineage has < 20 cells), section values averaged; (c) CLR of niche
proportions, niches = k-means (k = 6, seed 0) on coarse-lineage neighbour fractions within 50 um, one fit on <= 5,000
cells per section pooled over all datasets.
Effect = mean(group A) - mean(group B) (paired: mean of differences); 95% CI: bootstrap over units within groups
(2,000, seed 0). Tests: two-sided Mann-Whitney (Wilcoxon signed-rank for paired).
Panel check: same-block platform differences (CosMx 1K - Xenium 377, 16 blocks; CosMx 6K - Xenium 5K, 4 blocks) per
feature, as the scale of shifts that labels/panel alone produce. Label check: label_quality.csv (ratio < 2 = weak).
Outputs: unit_features.csv, niche_centroids.csv, contrasts.csv, replication.csv, platform_effect.csv
"""
import os
import numpy as np, pandas as pd
from scipy import stats
from sklearn.cluster import KMeans

HERE = os.path.dirname(os.path.abspath(__file__))
COARSE = ["Epithelial", "Stromal", "Myeloid", "Lymphoid", "Plasma"]
K_NICHE, MIN_LIN, NBOOT = 6, 20, 2000


def clr(m):
    l = np.log(m)
    return l - l.mean(1, keepdims=True)


def unit_key(r):
    if r.dataset == "C1_CosMx6K" or r.dataset == "SAHA_H_CosMx1K":
        return f"{r.dataset}|{r.patient}"
    return f"{r.dataset}|{r.block}"


def features():
    meta = pd.read_csv(f"{HERE}/unit_meta.csv")
    comp = pd.read_csv(f"{HERE}/unit_comp.csv")
    nh = pd.read_csv(f"{HERE}/unit_nhood.csv")
    fr = pd.read_parquet(f"{HERE}/unit_frac.parquet")
    # niches
    fit = fr.groupby("section", group_keys=False).apply(lambda d: d.sample(min(len(d), 5000), random_state=0))
    km = KMeans(K_NICHE, n_init=10, random_state=0).fit(fit[COARSE].to_numpy())
    fr["niche"] = km.predict(fr[COARSE].to_numpy())
    cen = pd.DataFrame(km.cluster_centers_, columns=COARSE)
    cen["name"] = [" + ".join(r.sort_values(ascending=False).index[:2][r.sort_values(ascending=False).values[:2] > .2])
                   for _, r in cen[COARSE].iterrows()]
    cen["name"] = [f"N{i}:{n}" for i, n in enumerate(cen.name)]
    cen.round(3).to_csv(f"{HERE}/niche_centroids.csv", index_label="niche")
    nprop = fr.groupby("section").niche.value_counts().unstack(fill_value=0).reindex(columns=range(K_NICHE), fill_value=0)
    rows = []
    for sec, m in meta.set_index("section").iterrows():
        f = {}
        for sch in ("coarse", "fine"):
            c = comp[(comp.section == sec) & (comp.scheme == sch)]
            if len(c):
                v = clr((c.n.to_numpy(float) + .5)[None])[0]
                f.update({f"comp|{sch}|{l}": x for l, x in zip(c.lineage, v)})
                h = nh[(nh.section == sec) & (nh.scheme == sch)]
                ok = (h.n1 >= MIN_LIN) & (h.n2 >= MIN_LIN)
                f.update({f"nhood|{sch}|{a}~{b}": (x if o else np.nan) for a, b, x, o in zip(h.l1, h.l2, h.log2oe, ok)})
        v = clr((nprop.loc[sec].to_numpy(float) + .5)[None])[0]
        f.update({f"niche|coarse|{cen.name[i]}": x for i, x in enumerate(v)})
        rows.append(dict(section=sec, **m.to_dict(), **f))
    df = pd.DataFrame(rows)
    df["unit"] = [unit_key(r) for r in df.itertuples()]
    feat = [c for c in df.columns if "|" in c and c.split("|")[0] in ("comp", "nhood", "niche")]
    u = df.groupby("unit").agg({**{c: "first" for c in ("dataset", "cohort", "platform", "patient", "block", "tissue", "state")},
                                **{c: "mean" for c in feat}, "n_labelled": "sum", "section": "count"}).reset_index()
    u = u.rename(columns={"section": "n_sections"})
    u.to_csv(f"{HERE}/unit_features.csv", index=False)
    return u, feat, cen


def boot_diff(a, b, rng, paired=False):
    if paired:
        d = a - b
        bs = d[rng.integers(0, len(d), (NBOOT, len(d)))].mean(1)
    else:
        bs = a[rng.integers(0, len(a), (NBOOT, len(a)))].mean(1) - b[rng.integers(0, len(b), (NBOOT, len(b)))].mean(1)
    return np.quantile(bs, [.025, .975])


def contrast(name, A, B, feat, paired=False, center=False):
    rng = np.random.default_rng(0)
    if center:
        AB = pd.concat([A.assign(_g="A"), B.assign(_g="B")])
        AB[feat] = AB[feat] - AB.groupby("tissue")[feat].transform("mean")
        A, B = AB[AB._g == "A"], AB[AB._g == "B"]
    out = []
    for f in feat:
        if paired:
            m = A[["patient", f]].merge(B[["patient", f]], on="patient", suffixes=("_a", "_b")).dropna()
            a, b = m[f"{f}_a"].to_numpy(), m[f"{f}_b"].to_numpy()
            if len(a) < 3:
                continue
            p = stats.wilcoxon(a - b).pvalue if (a != b).any() else np.nan
            eff, n = (a - b).mean(), f"{len(a)} pairs"
        else:
            a, b = A[f].dropna().to_numpy(), B[f].dropna().to_numpy()
            if len(a) < 2 or len(b) < 2:
                continue
            p = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
            eff, n = a.mean() - b.mean(), f"{len(a)} vs {len(b)}"
        lo, hi = boot_diff(a, b, rng, paired)
        fam, sch, feature = f.split("|")
        out.append(dict(contrast=name, family=fam, scheme=sch, feature=feature, n=n, effect=eff, ci_lo=lo, ci_hi=hi, p=p))
    o = pd.DataFrame(out)
    if len(o):
        ok = o.p.notna()
        o.loc[ok, "q"] = stats.false_discovery_control(o.loc[ok, "p"])
    return o


if __name__ == "__main__":
    u, feat, cen = features()
    print(cen.to_string())
    coarse = [f for f in feat if f.split("|")[1] == "coarse"]
    fine = [f for f in feat if f.split("|")[1] == "fine"]
    g = lambda ds, **kw: u[(u.dataset == ds) & np.logical_and.reduce([u[k] == v for k, v in kw.items()] or [np.ones(len(u), bool)])]
    C = []
    C.append(contrast("C1 cohort1 vs healthy", g("C1_CosMx6K"), g("SAHA_H_CosMx1K"), coarse))
    for ds, tag in (("C2_CosMx1K", "C2a"), ("C2_Xenium377", "C2b")):
        INF, NI = g(ds, state="Inflamed"), g(ds, state="Non-inflamed")
        C.append(contrast(f"{tag} pooled INF vs NI (tissue-centred)", INF, NI, coarse + fine, center=True))
        C.append(contrast(f"{tag} pooled INF vs NI (uncentred)", INF, NI, coarse + fine))
        for t in ("Ileum", "Rectum"):
            C.append(contrast(f"{tag} {t} INF vs NI", INF[INF.tissue == t], NI[NI.tissue == t], coarse + fine))
        both = set(INF.patient) & set(NI.patient)
        C.append(contrast(f"{tag} paired INF vs NI (4 patients, sites swapped)", INF[INF.patient.isin(both)],
                          NI[NI.patient.isin(both)], coarse + fine, paired=True))
    C.append(contrast("C2 ileum (1K) vs healthy ileum", g("C2_CosMx1K", tissue="Ileum"), g("SAHA_H_CosMx1K"), coarse + fine))
    C.append(contrast("C2 ileum NI (1K) vs healthy ileum", g("C2_CosMx1K", tissue="Ileum", state="Non-inflamed"), g("SAHA_H_CosMx1K"), coarse + fine))
    res = pd.concat(C, ignore_index=True)
    # C2c descriptive: inflamed mean - non-inflamed on 6K and 5K (1 vs 2 blocks; no test)
    for ds in ("C2_CosMx6K", "C2_Xenium5K"):
        INF, NI = g(ds, state="Inflamed"), g(ds, state="Non-inflamed")
        rows = [dict(contrast=f"C2c {ds} INF vs NI (descriptive)", family=f.split("|")[0], scheme=f.split("|")[1],
                     feature=f.split("|")[2], n=f"{len(INF)} vs {len(NI)}", effect=INF[f].mean() - NI[f].mean())
                for f in coarse + fine]
        res = pd.concat([res, pd.DataFrame(rows)], ignore_index=True)
    res.to_csv(f"{HERE}/contrasts.csv", index=False)
    # label-quality flags
    lq = pd.read_csv(f"{HERE}/label_quality.csv")
    weak = {(r.dataset, r.level, r.lineage) for r in lq.itertuples() if r.ratio < 2}

    def flags(feature, scheme, datasets):
        lins = feature.replace("N", "").split("~") if "~" in feature else [feature]
        return ";".join(sorted({f"{d.split('_', 1)[1]}:{l}" for d in datasets for l in lins if (d, scheme, l) in weak}))
    # platform effect (same blocks)
    pe = []
    for a, b in (("C2_CosMx1K", "C2_Xenium377"), ("C2_CosMx6K", "C2_Xenium5K")):
        A, Bx = u[u.dataset == a].set_index("block"), u[u.dataset == b].set_index("block")
        common = A.index.intersection(Bx.index)
        for f in coarse + fine:
            d = (A.loc[common, f] - Bx.loc[common, f]).dropna()
            if len(d):
                pe.append(dict(pair=f"{a} - {b}", family=f.split("|")[0], scheme=f.split("|")[1], feature=f.split("|")[2],
                               n_blocks=len(d), median_diff=d.median(), median_abs_diff=d.abs().median()))
    pe = pd.DataFrame(pe); pe.to_csv(f"{HERE}/platform_effect.csv", index=False)
    # replication table
    key = ["family", "scheme", "feature"]
    piv = lambda name: res[res.contrast == name].set_index(key)[["effect", "ci_lo", "ci_hi", "p", "q"]]
    c1, c2a, c2b = piv("C1 cohort1 vs healthy"), piv("C2a pooled INF vs NI (tissue-centred)"), piv("C2b pooled INF vs NI (tissue-centred)")
    sup = piv("C2 ileum (1K) vs healthy ileum")
    rep = c1.add_prefix("C1_").join(c2a.add_prefix("C2a_"), how="outer").join(c2b.add_prefix("C2b_"), how="outer") \
        .join(sup[["effect", "p"]].add_prefix("C2ileVsH_"), how="left")
    pe1 = pe[pe.pair.str.startswith("C2_CosMx1K")].set_index(key)
    rep = rep.join(pe1[["median_diff", "median_abs_diff"]].add_prefix("platform1K377_"), how="left")
    rep = rep.reset_index()
    s = np.sign
    rep["same_sign_C1_C2a_C2b"] = (s(rep.C1_effect) == s(rep.C2a_effect)) & (s(rep.C2a_effect) == s(rep.C2b_effect))
    rep["same_sign_C2a_C2b"] = s(rep.C2a_effect) == s(rep.C2b_effect)
    rep["min_q"] = rep[["C1_q", "C2a_q", "C2b_q"]].min(1)
    rep["REPLICATED"] = (rep.scheme == "coarse") & rep.same_sign_C1_C2a_C2b & (rep.min_q < .05)
    rep["C2_REPLICATED"] = rep.same_sign_C2a_C2b & (rep[["C2a_q", "C2b_q"]].min(1) < .05)
    rep["C1_within_platform_noise"] = rep.C1_effect.abs() < rep.platform1K377_median_abs_diff
    rep["weak_labels"] = [flags(r.feature, r.scheme, ["C1_CosMx6K", "SAHA_H_CosMx1K", "C2_CosMx1K", "C2_Xenium377"]
                                if r.scheme == "coarse" else ["C2_CosMx1K", "C2_Xenium377"]) for r in rep.itertuples()]
    rep.to_csv(f"{HERE}/replication.csv", index=False)
    pd.set_option("display.width", 320); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 30)
    print("n features:", len(rep), "| REPLICATED:", int(rep.REPLICATED.sum()), "| C2_REPLICATED:", int(rep.C2_REPLICATED.sum()))
    print("min q per contrast:", res.groupby("contrast").q.min().round(4).to_dict())
    cols = ["family", "scheme", "feature", "C1_effect", "C1_q", "C2a_effect", "C2a_q", "C2b_effect", "C2b_q",
            "C2ileVsH_effect", "C2ileVsH_p", "platform1K377_median_abs_diff", "same_sign_C1_C2a_C2b", "REPLICATED",
            "C2_REPLICATED", "weak_labels"]
    print(rep[rep.scheme == "coarse"][cols].round(3).to_string(index=False))
    print(rep[(rep.scheme == "fine") & ((rep.C2a_q < .2) | (rep.C2b_q < .2))][cols].round(3).to_string(index=False))

#!/usr/bin/env python
"""Per-core CosMx vs Xenium agreement with independent labels + label-free pseudobulk (local).

Inputs: out/cluster_marker_means.csv + out/cluster_core_counts.csv + out/annotation_info.json
(from 01_independent_annotation.py on Cayuga, rsynced here),
../results/a2/per_core_cosmx_vs_xenium.csv (label-transfer values + the core list) and
../results/a2/per_core_pseudobulk_shared_genes.parquet.
Marker rule (fixed before any cross-platform comparison was looked at): within one slide x
platform x resolution, each marker's cluster means are min-max scaled across clusters with
>= 200 cells (so a platform's background floor and dynamic range cancel); lineage score = mean
scaled value over its markers; cluster label = argmax lineage; "Unassigned" if the cluster has
< 200 cells or its best score < 0.3.
Outputs: cluster_labels.csv, per_sample_composition_independent.csv, same_vs_different.csv, pseudobulk_label_free.csv,
summary.json. Deterministic (no sampling).
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr, mannwhitneyu

D = Path(SAHA_DATA_DIR, "analysis/E_pros_depth/label_free")
A2 = D.parent / "results/a2"
LIN = ["Epithelial", "Fibroblast/muscle", "Endothelial", "Myeloid/mast", "Plasma", "T/B"]
LABELINGS = {"independent_res1.0": "lin_res1.0", "independent_res0.5": "lin_res0.5",
             "independent_res2.0": "lin_res2.0", "transfer_lineage": "transfer"}

ref = pd.read_csv(A2 / "per_core_cosmx_vs_xenium.csv", dtype={"core": str})
cores = {s: list(d.core) for s, d in ref.groupby("slide")}
MIN_CELLS, MIN_SCORE = 200, 0.3
info = json.load(open(D / "out/annotation_info.json"))
mm = pd.read_csv(D / "out/cluster_marker_means.csv")
cc = pd.read_csv(D / "out/cluster_core_counts.csv", dtype={"core": str})
lab_rows = []
for (s, plat, r), d in mm.groupby(["slide", "platform", "res"]):
    mk = info[s]["markers_used"]
    big = d.n_cells >= MIN_CELLS
    G = d[sum(mk.values(), [])]
    lo, hi = G[big].min(), G[big].max()
    Z = ((G - lo) / (hi - lo).replace(0, np.nan)).clip(0, 1)
    S = pd.DataFrame({k: Z[v].mean(1) for k, v in mk.items()})
    lab = S.idxmax(1).where((S.max(1) >= MIN_SCORE) & big, "Unassigned")
    lab_rows.append(S.assign(slide=s, platform=plat, res=r, cluster=d.cluster.values, n_cells=d.n_cells.values,
                             label=lab.values, margin=(np.sort(S.values, 1)[:, -1] - np.sort(S.values, 1)[:, -2])))
labs = pd.concat(lab_rows)
labs.to_csv(D / "cluster_labels.csv", index=False)
cc = cc.merge(labs[["slide", "platform", "res", "cluster", "label"]], on=["slide", "platform", "res", "cluster"])
# long table: one 'labeling' per resolution (independent) + the coarsened transfer labels (res-independent)
indep = cc.assign(labeling="lin_res" + cc.res.astype(str), lineage=cc.label)
trans = cc[cc.res == 1.0].assign(labeling="transfer", lineage=cc.transfer)
cnt = pd.concat([indep, trans])[["slide", "platform", "core", "labeling", "lineage", "n"]]
cnt = cnt.groupby(["slide", "platform", "core", "labeling", "lineage"]).n.sum().reset_index()

# whole-slide lineage fractions (all QC cells, in-core or not) and cell-level overlap with the transfer labels
plaus = (indep[indep.res == 1.0].groupby(["slide", "platform", "lineage"]).n.sum()
         / indep[indep.res == 1.0].groupby(["slide", "platform"]).n.sum()).unstack().round(4)
incore = cc[(cc.res == 1.0) & cc.core.isin(set(ref.core.astype(str)))]
xt = incore.groupby(["platform", "label", "transfer"]).n.sum().unstack(fill_value=0)
xt.to_csv(D / "crosstab_independent_vs_transfer_res1.csv")
ok = incore[incore.label.isin(LIN) & incore.transfer.isin(LIN)]
concord = (ok[ok.label == ok.transfer].groupby("platform").n.sum() / ok.groupby("platform").n.sum()).round(4).to_dict()
print("whole-slide lineage fractions, res 1.0:\n", plaus.to_string())
print("cell-level concordance independent vs transfer (both assigned):", concord)


def fracs(lab, s, plat):
    d = cnt[(cnt.labeling == lab) & (cnt.slide == s) & (cnt.platform == plat) & cnt.lineage.isin(LIN)]
    F = d.pivot_table(index="core", columns="lineage", values="n", aggfunc="sum", fill_value=0)
    F = F.reindex(index=cores[s], columns=LIN, fill_value=0)
    return F.div(F.sum(1), axis=0)


def unassigned(lab, s, plat):
    d = cnt[(cnt.labeling == lab) & (cnt.slide == s) & (cnt.platform == plat) & cnt.core.isin(cores[s])]
    return float(d[~d.lineage.isin(LIN)].n.sum() / d.n.sum())


def corr(a, b, f):
    return f(a, b)[0] if np.std(a) > 0 and np.std(b) > 0 else np.nan


per, svd, summ = [], [], {}
for name, lab in LABELINGS.items():
    for s in ["A2", "A3"]:
        C, X = fracs(lab, s, "CosMx"), fracs(lab, s, "Xenium")
        # lineages never seen on either platform on this slide (e.g. T/B under transfer) are dropped
        used = [l for l in LIN if (C[l].sum() + X[l].sum()) > 0]
        C, X = C[used], X[used]
        Cc, Xc = C - C.mean(), X - X.mean()  # centred on the slide's mean composition per platform
        for k in cores[s]:
            per.append(dict(labeling=name, slide=s, core=k, n_lineages=len(used),
                            pearson=corr(C.loc[k], X.loc[k], pearsonr),
                            spearman=corr(C.loc[k], X.loc[k], spearmanr),
                            centred_pearson=corr(Cc.loc[k], Xc.loc[k], pearsonr),
                            **{f"cosmx_{l}": C.loc[k, l] for l in used}, **{f"xenium_{l}": X.loc[k, l] for l in used}))
            for j in cores[s]:
                svd.append(dict(labeling=name, slide=s, cosmx_core=k, xenium_core=j, same=k == j,
                                pearson=corr(C.loc[k], X.loc[j], pearsonr),
                                spearman=corr(C.loc[k], X.loc[j], spearmanr),
                                centred_pearson=corr(Cc.loc[k], Xc.loc[j], pearsonr)))
        summ.setdefault(name, {})[s] = dict(lineages=used, n_cores=len(cores[s]),
            unassigned_frac_cosmx=unassigned(lab, s, "CosMx"), unassigned_frac_xenium=unassigned(lab, s, "Xenium"),
            mean_frac_cosmx=C.mean().round(4).to_dict(), mean_frac_xenium=X.mean().round(4).to_dict())
per, svd = pd.DataFrame(per), pd.DataFrame(svd)

for (name, s), d in svd.groupby(["labeling", "slide"]):
    o = summ[name][s]
    for m in ["pearson", "spearman", "centred_pearson"]:
        same, diff = d[d.same][m].dropna(), d[~d.same][m].dropna()
        top = d.dropna(subset=[m]).loc[lambda t: t.groupby("cosmx_core")[m].idxmax()]
        # per CosMx core: fraction of other Xenium cores its own core beats (1 = perfectly identifying)
        beat = [(g[~g.same][m] < g[g.same][m].iloc[0]).mean() for _, g in d.groupby("cosmx_core")]
        o[m] = dict(same_median=same.median(), diff_median=diff.median(), gap=same.median() - diff.median(),
                    same_iqr=[same.quantile(.25), same.quantile(.75)],
                    mwu_p=mannwhitneyu(same, diff, alternative="greater").pvalue,
                    self_best_match_frac=float((top.cosmx_core == top.xenium_core).mean()),
                    median_frac_mismatched_beaten=float(np.nanmedian(beat)))
# original 10-type label-transfer values for reference
summ["marker_rule"] = dict(min_cells=MIN_CELLS, min_score=MIN_SCORE, markers=info["A2"]["markers_used"])
summ["slide_lineage_fractions_res1"] = {f"{a}_{b}": v for (a, b), v in plaus.fillna(0).to_dict("index").items()}
summ["cell_concordance_independent_vs_transfer_res1"] = concord
summ["transfer_10type_original"] = {s: dict(pearson_median=d.composition_pearson.median(), n_cores=len(d))
                                    for s, d in ref.groupby("slide")}

# label-free: per-core pseudobulk on shared genes, per-gene centring (same filter as 02c_core_contrast.py)
pb = pd.read_parquet(A2 / "per_core_pseudobulk_shared_genes.parquet")
pbr = []
for s, d in pb.groupby("slide"):
    C = d.pivot(index="gene", columns="core", values="cosmx"); X = d.pivot(index="gene", columns="core", values="xenium")
    keep = ((C >= 5).mean(1) >= 0.8) & ((X >= 5).mean(1) >= 0.8)
    C, X = C[keep], X[keep]
    lc = np.log2(C / C.sum() * 1e6 + 1); lx = np.log2(X / X.sum() * 1e6 + 1)
    dc = lc.sub(lc.mean(1), axis=0); dx = lx.sub(lx.mean(1), axis=0)
    for k in C.columns:
        for j in X.columns:
            pbr.append(dict(slide=s, cosmx_core=k, xenium_core=j, same=k == j, n_genes=int(keep.sum()),
                            centred_pearson=pearsonr(dc[k], dx[j])[0], centred_spearman=spearmanr(dc[k], dx[j])[0],
                            raw_logcpm_pearson=pearsonr(lc[k], lx[j])[0]))
pbr = pd.DataFrame(pbr)
summ["pseudobulk_label_free"] = {}
for s, d in pbr.groupby("slide"):
    o = summ["pseudobulk_label_free"][s] = dict(n_genes=int(d.n_genes.iloc[0]), n_cores=int(d.same.sum()))
    for m in ["centred_pearson", "centred_spearman", "raw_logcpm_pearson"]:
        same, diff = d[d.same][m], d[~d.same][m]
        top = d.loc[d.groupby("cosmx_core")[m].idxmax()]
        o[m] = dict(same_median=same.median(), diff_median=diff.median(), gap=same.median() - diff.median(),
                    mwu_p=mannwhitneyu(same, diff, alternative="greater").pvalue,
                    self_best_match_frac=float((top.cosmx_core == top.xenium_core).mean()))

per.to_csv(D / "per_sample_composition_independent.csv", index=False)
svd.to_csv(D / "same_vs_different_composition.csv", index=False)
pbr.to_csv(D / "pseudobulk_label_free.csv", index=False)
json.dump(summ, open(D / "summary.json", "w"), indent=1, default=float)

# headline print
for name in LABELINGS:
    for s in ["A2", "A3"]:
        o = summ[name][s]
        print(f"{name:20s} {s} n={o['n_cores']} " + "  ".join(
            f"{m}: same {o[m]['same_median']:.3f} diff {o[m]['diff_median']:.3f} best {o[m]['self_best_match_frac']:.2f}"
            for m in ["pearson", "spearman", "centred_pearson"]) + f"  unassigned C/X {o['unassigned_frac_cosmx']:.3f}/{o['unassigned_frac_xenium']:.3f}")
print("transfer 10-type original:", summ["transfer_10type_original"])
for s, o in summ["pseudobulk_label_free"].items():
    print("pseudobulk", s, {m: {k: round(v, 3) for k, v in o[m].items()} for m in ["centred_pearson", "centred_spearman", "raw_logcpm_pearson"]})

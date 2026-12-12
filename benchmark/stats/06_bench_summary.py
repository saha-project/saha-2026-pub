"""Benchmark headline values with one aggregation rule, core-bootstrap CIs, seed spread, distance strata and
background / ceiling filters (Referee 2 M5.1-M5.5), 2026-11-23. Local; reads J_referee2/outputs/*_stats.parquet.

Rule for every per-target metric: r per target per fold -> mean of the two folds -> median over the targets present
in BOTH folds (n reported). Macro-F1: mean of the two folds.
CI: 2,000 bootstrap resamples of test-slide cores (with replacement, independently per test slide); the statistic
is recomputed from the resampled per-core sufficient statistics, so the CI covers between-core variation within the
two slides (not between-slide or between-patient variation: the core -> patient map is not available).
Seeds: models with SVD/PCA (and kNN subsample / logistic subsample) re-fit with seeds 0-4; headline per seed.
Outputs: outputs/bench_headlines.csv, outputs/bench_perfold.csv, outputs/t2_by_distance.csv, outputs/bench_background.csv
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
from pathlib import Path
import numpy as np, pandas as pd

A = Path(f"{SAHA_DATA_DIR}/analysis")
O = A / "J_referee2/outputs"; I = A / "I_depth_benchmark"
NB = 2000; rng = np.random.default_rng(0)
K = ["n", "sp_", "st", "spp", "stt", "spt"]
FOLDS = ["A2->A3", "A3->A2"]


def r_arr(S):  # S [..., 6]
    n, sp_, st, spp, stt, spt = np.moveaxis(S, -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (spt - sp_ * st / n) / np.sqrt((spp - sp_ ** 2 / n) * (stt - st ** 2 / n))


def cube(d):
    """per-core stats -> array [cores, targets, 6] (missing = 0), core list, target list."""
    cores = sorted(d.group.unique()); tg = sorted(d.target.unique())
    X = np.zeros((len(cores), len(tg), 6))
    ci = pd.Index(cores).get_indexer(d.group); ti = pd.Index(tg).get_indexer(d.target)
    X[ci, ti] = d[K].values
    return X, cores, tg


def weights(ncore):
    return rng.multinomial(ncore, np.full(ncore, 1 / ncore), NB).astype(float)  # [NB, cores]


def percell(d, W=None):
    """per-target per-cell r (full data) and bootstrap [NB, targets]."""
    X, cores, tg = cube(d)
    full = r_arr(X.sum(0))
    boot = r_arr(np.einsum("bc,ctk->btk", W, X)) if W is not None else None
    return pd.Series(full, tg), (pd.DataFrame(boot, columns=tg) if boot is not None else None)


def pseudobulk(d, W=None):
    """per-target Pearson over cores of core means (cores ending 'none' dropped); weighted for bootstrap."""
    keep = ~pd.Index(sorted(d.group.unique())).str.endswith("none")  # W columns follow sorted groups
    W = W[:, keep] if W is not None else None
    d = d[~d.group.str.endswith("none")]
    X, cores, tg = cube(d)
    M = np.stack([X[..., 1] / X[..., 0], X[..., 2] / X[..., 0]], -1)  # [cores, tg, 2]

    def wr(w):  # w [cores]
        w = w / w.sum(); mp = (w[:, None] * M[..., 0]).sum(0); mt = (w[:, None] * M[..., 1]).sum(0)
        a, b = M[..., 0] - mp, M[..., 1] - mt
        return (w[:, None] * a * b).sum(0) / np.sqrt((w[:, None] * a * a).sum(0) * (w[:, None] * b * b).sum(0))
    full = pd.Series(wr(np.ones(len(cores))), tg)
    boot = pd.DataFrame(np.stack([wr(w) for w in W]), columns=tg) if W is not None else None
    return full, boot


def headline(fn, dsel, targets=None):
    """Unified rule on two folds + core bootstrap. Returns dict(value, lo, hi, n, f1, f2, f1_lo.. )."""
    full, boot = {}, {}
    for f in FOLDS:
        d = dsel(f)
        if targets is not None:
            d = d[d.target.isin(targets)]
        ncore = d.group.str.split("|").str[0].nunique()
        # bootstrap over cores: for T2 groups are core|bin -> expand core weights to groups
        cores = sorted(d.group.unique()); core_of = pd.Index(sorted({c.split("|")[0] for c in cores}))
        Wc = weights(len(core_of)); W = Wc[:, core_of.get_indexer([c.split("|")[0] for c in cores])]
        full[f], boot[f] = fn(d, W)
    common = full[FOLDS[0]].dropna().index.intersection(full[FOLDS[1]].dropna().index)
    v = ((full[FOLDS[0]][common] + full[FOLDS[1]][common]) / 2).median()
    b = ((boot[FOLDS[0]][common] + boot[FOLDS[1]][common]) / 2).median(1)
    out = dict(value=v, lo=b.quantile(.025), hi=b.quantile(.975), n_targets=len(common))
    for f in FOLDS:
        out[f"{f}_median"] = full[f].median(); out[f"{f}_lo"] = boot[f].median(1).quantile(.025); out[f"{f}_hi"] = boot[f].median(1).quantile(.975)
        out[f"{f}_n"] = full[f].notna().sum()
    out["mean_of_fold_medians"] = np.mean([full[f].median() for f in FOLDS])
    return out, full


rows, perfold = [], []


def add(task, metric, model, out, published=None, seeds=None, note=""):
    r = dict(task=task, metric=metric, model=model, published=published, note=note, **out)
    if seeds is not None:
        r.update(seed_values=";".join(f"{x:.4f}" for x in seeds), seed_sd=np.std(seeds, ddof=1), seed_range=max(seeds) - min(seeds))
    rows.append(r); print(task, metric, model, {k: round(v, 3) if isinstance(v, float) else v for k, v in out.items() if k in ("value", "lo", "hi", "n_targets")}, flush=True)


def seed_values(fn, D, model, targets=None):
    vals = []
    for s in sorted(D[D.model == model].seed.unique()):
        o, _ = headline(fn, lambda f: D[(D.fold == f) & (D.model == model) & (D.seed == s)], targets)
        vals.append(o["value"])
    return vals


ceil = pd.read_csv(I / "ceiling/per_gene_ceiling.csv")
cmean = ceil.groupby("gene").ceiling.mean()
bg = pd.read_csv(O / "feature_background.csv")
negmax = bg[bg.kind == "negative"].groupby("slide").mean_count.max()
gm = bg[bg.kind == "gene"].pivot(index="feature", columns="slide", values="mean_count")
above = gm.index[(gm["A2"] > negmax["A2"]) & (gm["A3"] > negmax["A3"])]
size = pd.read_csv(O / "target_size_tracking.csv") if (O / "target_size_tracking.csv").exists() else None

# ---------------- T1 ----------------
if (O / "t1_stats.parquet").exists():
    D = pd.read_parquet(O / "t1_stats.parquet")
    for model, pub in [("ridge_pc50", 0.11), ("ridge_1k", None), ("knn30", None), ("celltype_mean", None)]:
        sel = lambda f, m=model: D[(D.fold == f) & (D.model == m) & (D.seed == 0)]
        o, full = headline(percell, sel)
        sv = seed_values(percell, D, model) if D[D.model == model].seed.nunique() > 1 else None
        add("T1", "per-cell r (median over genes)", model, o, pub, sv)
        perfold += [dict(task="T1", model=model, fold=f, gene=g, r=v) for f in FOLDS for g, v in full[f].items()]
        o, _ = headline(pseudobulk, sel)
        add("T1", "core pseudobulk r", model, o, 0.80 if model == "ridge_pc50" else None)
        if model == "ridge_pc50":
            o, _ = headline(percell, sel, targets=above)
            add("T1", "per-cell r, genes above neg-probe max on both slides", model, o)
            # ceiling-normalised: per gene (two-fold mean r) / mean ceiling, median over common genes
            c = pd.concat(full, axis=1).dropna(); c = c[c.index.isin(cmean.index)]
            ratio = (c.mean(1) / cmean[c.index]); ab = ratio[ratio.index.isin(above)]
            add("T1", "ceiling-normalised r (median of r/ceiling)", model,
                dict(value=ratio.median(), n_targets=len(ratio), above_bg_value=ab.median(), above_bg_n=len(ab)), 0.197)
            add("T1", "noise ceiling (median over genes)", "split-half", dict(value=cmean[c.index].median(), n_targets=len(c),
                above_bg_value=cmean[ab.index].median(), above_bg_n=len(ab)), 0.57)

# ---------------- T2 ----------------
if (O / "t2_stats.parquet").exists():
    D = pd.read_parquet(O / "t2_stats.parquet")
    gmap = pd.read_csv(O / "t2_marker_gene_map.csv", index_col=0).gene
    m2 = pd.read_csv(I / "t2/metrics_per_marker.csv")
    det = m2.drop_duplicates("marker").set_index("marker").gene_detection
    hi = det.index[det >= 0.10]
    D2 = (D.assign(group=D.group.str.split("|").str[0])
            .groupby(["fold", "model", "seed", "group", "target"], as_index=False)[K].sum())  # bins summed per core
    for model, pub in [("ridge_hvg2000", 0.42), ("ridge_pca50", None), ("celltype_mean", 0.31), ("matched_gene", 0.02),
                       ("ridge_hvg2000_smooth10um", None), ("ridge_hvg2000_smooth20um", None)]:
        sel = lambda f, m=model: D[(D.fold == f) & (D.model == m) & (D.seed == 0)]
        sel2 = lambda f, m=model: D2[(D2.fold == f) & (D2.model == m) & (D2.seed == 0)]
        o, full = headline(percell, sel2)
        sv = seed_values(percell, D2, model) if D2[D2.model == model].seed.nunique() > 1 else None
        add("T2", "per-cell r, all markers", model, o, pub, sv)
        perfold += [dict(task="T2", model=model, fold=f, gene=g, r=v) for f in FOLDS for g, v in full[f].items()]
        o, _ = headline(percell, sel2, targets=hi)
        add("T2", "per-cell r, markers with gene detected in >=10% of cells", model, o, 0.63 if model == "ridge_hvg2000" else None)
        for b, lab in [("le1", "pair distance <= 1 um"), ("1to3", "pair distance 1-3 um")]:
            o, _ = headline(percell, lambda f: sel(f)[sel(f).group.str.endswith("|" + b)])
            add("T2", f"per-cell r, all markers, {lab}", model, o)
    T2d = pd.read_parquet(O / "t2_stats.parquet")
    nb = T2d[(T2d.model == "celltype_mean") & (T2d.target == T2d.target.iloc[0])].assign(bin=lambda d: d.group.str.split("|").str[1]).groupby(["fold", "bin"]).n.sum()
    nb.rename("cells").reset_index().to_csv(O / "t2_cells_by_distance.csv", index=False)

# ---------------- T3 ----------------
if (O / "t3_ct_confusion.parquet").exists():
    Cf = pd.read_parquet(O / "t3_ct_confusion.parquet")

    def macro_f1(c):
        lab = sorted(set(c.true) | set(c.pred))
        tp = c[c.true == c.pred].groupby("true").n.sum().reindex(lab, fill_value=0)
        fp = c[c.true != c.pred].groupby("pred").n.sum().reindex(lab, fill_value=0)
        fn = c[c.true != c.pred].groupby("true").n.sum().reindex(lab, fill_value=0)
        return float((2 * tp / (2 * tp + fp + fn)).mean())

    def f1_boot(c):
        cores = sorted(c.core.unique()); W = weights(len(cores)); ci = pd.Index(cores).get_indexer(c.core)
        return macro_f1(c), np.array([macro_f1(c.assign(n=c.n * w[ci])) for w in W])

    pub = {"own": 0.29, "majority": 0.05, "random": 0.07}
    for model in Cf.model.unique():
        res = {}
        for f in FOLDS:
            res[f] = f1_boot(Cf[(Cf.fold == f) & (Cf.model == model) & (Cf.seed == 0)])
        b = (res[FOLDS[0]][1] + res[FOLDS[1]][1]) / 2
        o = dict(value=(res[FOLDS[0]][0] + res[FOLDS[1]][0]) / 2, lo=np.quantile(b, .025), hi=np.quantile(b, .975), n_targets=10)
        for f in FOLDS:
            o[f"{f}_median"] = res[f][0]; o[f"{f}_lo"], o[f"{f}_hi"] = np.quantile(res[f][1], [.025, .975])
        sv = None
        if Cf[Cf.model == model].seed.nunique() > 1:
            sv = [np.mean([macro_f1(Cf[(Cf.fold == f) & (Cf.model == model) & (Cf.seed == s)]) for f in FOLDS]) for s in sorted(Cf[Cf.model == model].seed.unique())]
        add("T3", "macro-F1 (10 types)", model, o, pub.get(model), sv,
            "reference: uses test labels" if model == "core_oracle" else ("no image" if model in ("position", "area", "position+area") else ""))
    D = pd.read_parquet(O / "t3_expr_stats.parquet")
    for model in D.model.unique():
        sel = lambda f, m=model: D[(D.fold == f) & (D.model == m) & (D.seed == 0)]
        o, full = headline(percell, sel)
        sv = seed_values(percell, D, model) if D[D.model == model].seed.nunique() > 1 else None
        add("T3", "expression per-cell r (200 HVG)", model, o, 0.17 if model == "own" else None, sv,
            "reference: uses test labels" if model == "core_oracle" else "")
        perfold += [dict(task="T3", model=model, fold=f, gene=g, r=v) for f in FOLDS for g, v in full[f].items()]
        if model == "own":
            c = pd.concat(full, axis=1).dropna(); c = c[c.index.isin(cmean.index)]
            ratio = c.mean(1) / cmean[c.index]; ab = ratio[ratio.index.isin(above)]
            add("T3", "ceiling-normalised r (median of r/ceiling)", model, dict(value=ratio.median(), n_targets=len(ratio),
                above_bg_value=ab.median(), above_bg_n=len(ab)), 0.25)

H = pd.DataFrame(rows); H.to_csv(O / "bench_headlines.csv", index=False)
pd.DataFrame(perfold).to_csv(O / "bench_perfold_per_target.csv", index=False)

# background table for all targets (T1 + T3): mean counts vs neg probes, ceiling, size tracking, T1 r
B = gm.rename(columns=lambda s: f"mean_count_{s}").join(pd.read_csv(O / "feature_background.csv").query("kind=='gene'").pivot(index="feature", columns="slide", values="det_frac").rename(columns=lambda s: f"det_frac_{s}"))
B["above_negmax_both"] = B.index.isin(above)
B = B[B.index.isin(cmean.index)].join(cmean.rename("ceiling_mean"))
if size is not None:
    B = B.join(size.groupby("gene")[[c for c in size.columns if c.startswith("r_")]].mean())
PF = pd.DataFrame(perfold)
if len(PF):
    B = B.join(PF[(PF.task == "T1") & (PF.model == "ridge_pc50")].groupby("gene").r.mean().rename("t1_ridge_pc50_r"))
    B = B.join(PF[(PF.task == "T1") & (PF.model == "knn30")].groupby("gene").r.mean().rename("t1_knn30_r"))
B.index.name = "gene"; B.round(4).to_csv(O / "bench_background.csv")
print("negative-probe max mean count per cell:", negmax.round(4).to_dict(), "| targets above on both slides:", int(B.above_negmax_both.sum()), "of", len(B))

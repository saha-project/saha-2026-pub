"""B3. Task 3 nuclear baseline: headline values + 2,000-core bootstrap CIs, identical rule to J_referee2/scripts/06_bench_summary.py
(macro-F1 = mean of two folds; expression = median over targets in both folds of the two-fold mean per-cell r; cores resampled
with replacement independently per test slide). Reads N_optional/outputs/t3_{ct_confusion,expr_stats}.parquet (copied from Cayuga).
Output: N_optional/outputs/B_t3_nuclear_headlines.csv
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
from pathlib import Path
import numpy as np, pandas as pd
O = Path(SAHA_DATA_DIR, "analysis/N_optional") / "outputs"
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



def macro_f1(c):
    lab = sorted(set(c.true) | set(c.pred))
    tp = c[c.true == c.pred].groupby("true").n.sum().reindex(lab, fill_value=0)
    fp = c[c.true != c.pred].groupby("pred").n.sum().reindex(lab, fill_value=0)
    fn = c[c.true != c.pred].groupby("true").n.sum().reindex(lab, fill_value=0)
    return float((2 * tp / (2 * tp + fp + fn)).mean())

def f1_boot(c):
    cores = sorted(c.core.unique()); W = weights(len(cores)); ci = pd.Index(cores).get_indexer(c.core)
    return macro_f1(c), np.array([macro_f1(c.assign(n=c.n * w[ci])) for w in W])


rows = []
Cf = pd.read_parquet(O / "t3_ct_confusion.parquet")
for model in Cf.model.unique():
    res = {f: f1_boot(Cf[(Cf.fold == f) & (Cf.model == model)]) for f in FOLDS}
    b = (res[FOLDS[0]][1] + res[FOLDS[1]][1]) / 2
    rows.append(dict(metric="macro-F1", model=model, value=(res[FOLDS[0]][0] + res[FOLDS[1]][0]) / 2, lo=np.quantile(b, .025),
                     hi=np.quantile(b, .975), **{f"{f}": res[f][0] for f in FOLDS}))
D = pd.read_parquet(O / "t3_expr_stats.parquet")
for model in D.model.unique():
    o, full = headline(percell, lambda f, m=model: D[(D.fold == f) & (D.model == m)])
    rows.append(dict(metric="expression r", model=model, value=o["value"], lo=o["lo"], hi=o["hi"], n_targets=o["n_targets"],
                     **{f: o[f"{f}_median"] for f in FOLDS}))
H = pd.DataFrame(rows); H.to_csv(O / "B_t3_nuclear_headlines.csv", index=False)
print(H.round(3).to_string())

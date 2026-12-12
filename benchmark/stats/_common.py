"""Shared helpers for the Referee 2 benchmark re-runs (2026-11-23).

Models are re-fit exactly as in I_depth_benchmark/scripts/04-08 (same features, folds, targets); instead of
per-gene r only, each script saves per-core sufficient statistics of (prediction, target) on the test slide,
so core-level bootstrap CIs and any aggregation rule can be computed afterwards without the cell matrices.
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import numpy as np, pandas as pd, scipy.sparse as sp

B = f"{SAHA_DATA_DIR}/analysis/I_depth_benchmark"
J = f"{SAHA_DATA_DIR}/analysis/J_referee2"
FOLDS = [("A2", "A3"), ("A3", "A2")]
SEEDS = [0, 1, 2, 3, 4]


def lognorm(M):
    lib = np.asarray(M.sum(1)).ravel(); lib[lib == 0] = 1
    M = (sp.diags(1e4 / lib) @ M).tocsr(); M.data = np.log1p(M.data); return M


def pear_cols(P, T):
    P = P - P.mean(0); T = T - T.mean(0)
    return (P * T).sum(0) / np.sqrt((P * P).sum(0) * (T * T).sum(0) + 1e-12)


def group_stats(P, T, groups, targets, **tags):
    """Per-group sums n, Σp, Σt, Σp², Σt², Σpt for every target column (float64). Long DataFrame."""
    P = np.asarray(P, np.float64); T = np.asarray(T, np.float64)
    codes, uniq = pd.factorize(np.asarray(groups))
    G = sp.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(len(uniq), len(codes)))
    n = np.asarray(G.sum(1)).ravel()
    S = {k: G @ v for k, v in dict(sp_=P, st=T, spp=P * P, stt=T * T, spt=P * T).items()}
    k, m = len(uniq), P.shape[1]
    d = pd.DataFrame(dict(group=np.repeat(uniq, m), target=np.tile(np.asarray(targets), k), n=np.repeat(n, m),
                          **{c: v.ravel() for c, v in S.items()}))
    for a, b in tags.items():
        d[a] = b
    return d


def r_from_stats(d):
    """Pearson r per row of summed stats."""
    cov = d.spt - d.sp_ * d.st / d.n
    vp = d.spp - d.sp_ ** 2 / d.n; vt = d.stt - d.st ** 2 / d.n
    return cov / np.sqrt(vp * vt)


if __name__ == "__main__":  # self-check: summed group stats reproduce the direct Pearson r
    rng = np.random.default_rng(1)
    P, T = rng.normal(size=(500, 3)), rng.normal(size=(500, 3)); T[:, 0] += P[:, 0]
    d = group_stats(P, T, rng.integers(0, 7, 500).astype(str), ["a", "b", "c"])
    s = d.groupby("target")[["n", "sp_", "st", "spp", "stt", "spt"]].sum()
    assert np.allclose(r_from_stats(s).values, pear_cols(P, T)), "stats mismatch"
    print("ok")

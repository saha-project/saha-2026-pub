"""Niches + between-platform replication metrics from 02_spatial_stats.py outputs.

usage: python 03_replicate.py P1 P2 [P3]
Units = blocks / cores. No cell-level P values: per-unit statistics are compared between platforms.
P3 (healthy): each platform's statistic per core is the mean over its runs/sections; the same metrics between
runs of one platform (same core) are reported as a within-platform reference.
Writes rep_<pair>_{nhood,moran,niche,comp}_per_block.csv, rep_<pair>_across_blocks.csv, niche_centroids_<pair>.csv,
rep_summary.csv, rep_P1_mmp9_ifng.csv.
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import sys, itertools
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.cluster import KMeans

HERE = f"{SAHA_DATA_DIR}/analysis/D_platform/spatial_replicability"
TAB = f"{SAHA_DATA_DIR}/analysis/B_ibd/tables/field_axes_per_section_perm1000.csv"
LIN = ["Epithelial", "Mesenchymal", "Endothelial", "Myeloid", "T/NK", "B", "Plasma", "Neuron"]
K_NICHE, MIN_LIN, MIN_DET, ZSIG = 7, 20, 0.02, 1.96
PARTIAL_RATIO = 3  # blocks whose labelled-cell counts differ > 3x between platforms are flagged as partial coverage


def r_(a, b, f=pearsonr):
    ok = np.isfinite(a) & np.isfinite(b)
    return f(a[ok], b[ok])[0] if ok.sum() >= 3 and np.std(a[ok]) > 0 and np.std(b[ok]) > 0 else np.nan


def sig_overlap(za, zb, sa, sb):
    """fraction of features significant on A that are significant with the same sign on B (and B->A)."""
    a2b = (sa & sb & (np.sign(za) == np.sign(zb))).sum() / sa.sum() if sa.sum() else np.nan
    b2a = (sa & sb & (np.sign(za) == np.sign(zb))).sum() / sb.sum() if sb.sum() else np.nan
    return a2b, b2a, int(sa.sum()), int(sb.sum())


def cmp_nhood(A, B):
    m = A.merge(B, on=["l1", "l2"], suffixes=("_a", "_b"))
    m = m[(m[["n1_a", "n2_a", "n1_b", "n2_b"]] >= MIN_LIN).all(1)]
    za, zb, la, lb = (m[c].to_numpy(float) for c in ("z_a", "z_b", "log2oe_a", "log2oe_b"))
    a2b, b2a, na, nb = sig_overlap(za, zb, np.abs(za) > ZSIG, np.abs(zb) > ZSIG)
    return dict(n_pairs=len(m), r_z=r_(za, zb), rho_z=r_(za, zb, spearmanr), r_log2oe=r_(la, lb),
                sign_agree=np.mean(np.sign(la) == np.sign(lb)), n_sig_a=na, n_sig_b=nb, sig_a_in_b=a2b, sig_b_in_a=b2a)


def cmp_moran(A, B):
    m = A.merge(B, on="gene", suffixes=("_a", "_b"))
    out = {}
    for tag, mm in (("all", m), ("det", m[(m.frac_detected_a >= MIN_DET) & (m.frac_detected_b >= MIN_DET)])):
        ia, ib = mm.moran_I_a.to_numpy(float), mm.moran_I_b.to_numpy(float)
        bonf = 0.05 / max(len(mm), 1)
        sa = (mm.p_a < bonf).to_numpy() & (ia > 0.05); sb = (mm.p_b < bonf).to_numpy() & (ib > 0.05)
        a2b, b2a, na, nb = sig_overlap(ia, ib, sa, sb)
        out.update({f"{tag}_n_genes": len(mm), f"{tag}_r_I": r_(ia, ib), f"{tag}_rho_I": r_(ia, ib, spearmanr),
                    f"{tag}_sign_agree": np.mean(np.sign(ia) == np.sign(ib)) if len(mm) else np.nan,
                    f"{tag}_n_sig_a": na, f"{tag}_n_sig_b": nb, f"{tag}_sig_a_in_b": a2b, f"{tag}_sig_b_in_a": b2a,
                    f"{tag}_median_I_a": np.median(ia) if len(mm) else np.nan, f"{tag}_median_I_b": np.median(ib) if len(mm) else np.nan,
                    f"{tag}_top10_overlap": top_overlap(ia, ib)})
    return out


def top_overlap(a, b, q=0.9):
    """rank-based, scale-free: share of the top-decile genes on A that are also top-decile on B (chance = 0.10)."""
    if len(a) < 20:
        return np.nan
    ta, tb = a >= np.quantile(a, q), b >= np.quantile(b, q)
    return (ta & tb).sum() / ta.sum()


def cmp_vec(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return dict(r=r_(a, b), tvd=0.5 * np.abs(a / a.sum() - b / b.sum()).sum())


def niches(pair, F):
    fit = F.groupby(["platform", "unit"], group_keys=False).apply(lambda d: d.sample(min(len(d), 20000), random_state=0))
    km = KMeans(K_NICHE, n_init=10, random_state=0).fit(fit[LIN].to_numpy())
    F["niche"] = km.predict(F[LIN].to_numpy())
    cen = pd.DataFrame(km.cluster_centers_, columns=LIN)
    cen["name"] = [" + ".join(f"{l}" for l in r.sort_values(ascending=False).index[:2] if r[l] > 0.15) for _, r in cen[LIN].iterrows()]
    cen["share_cosmx"] = F[F.platform.str.startswith("CosMx")].niche.value_counts(normalize=True).sort_index().values
    cen["share_xenium"] = F[F.platform.str.startswith("Xenium")].niche.value_counts(normalize=True).reindex(range(K_NICHE), fill_value=0).values
    cen.round(3).to_csv(f"{HERE}/niche_centroids_{pair}.csv", index_label="niche")
    prop = F.groupby(["block", "platform", "unit"]).niche.value_counts(normalize=True).unstack(fill_value=0)
    lin_niche = F.groupby(["block", "platform", "unit", "lab"]).niche.value_counts(normalize=True).unstack(fill_value=0)
    lin_n = F.groupby(["block", "platform", "unit", "lab"]).size()
    return prop.reindex(columns=range(K_NICHE), fill_value=0), lin_niche.reindex(columns=range(K_NICHE), fill_value=0), lin_n, cen


def niches_matched(F, pa, pb):
    """per-platform k-means, niches matched by centroid correlation (Hungarian). Tests whether each platform
    finds the same niche structure without forcing one shared clustering."""
    from scipy.optimize import linear_sum_assignment
    lab, cen = {}, {}
    for p in (pa, pb):
        Fp = F[F.platform == p]
        fit = Fp.groupby("unit", group_keys=False).apply(lambda d: d.sample(min(len(d), 20000), random_state=0))
        km = KMeans(K_NICHE, n_init=10, random_state=0).fit(fit[LIN].to_numpy())
        lab[p] = pd.Series(km.predict(Fp[LIN].to_numpy()), index=Fp.index); cen[p] = km.cluster_centers_
    C = np.corrcoef(cen[pa], cen[pb])[:K_NICHE, K_NICHE:]
    ia, ib = linear_sum_assignment(-C)
    remap = dict(zip(ib, ia))  # platform-b niche -> matched platform-a niche id
    niche = pd.concat([lab[pa], lab[pb].map(remap)])
    prop = F.assign(niche=niche).groupby(["block", "platform", "unit"]).niche.value_counts(normalize=True).unstack(fill_value=0)
    return prop.reindex(columns=range(K_NICHE), fill_value=0), C[ia, ib]


def platform_mean(df, keys, cols):
    """mean over a platform's units within block (P3: runs/sections of one core)."""
    return df.groupby(["block", "platform"] + keys, as_index=False)[cols].mean()


def run(pair):
    NH = pd.read_csv(f"{HERE}/stats/{pair}_nhood.csv")
    MO = pd.read_csv(f"{HERE}/stats/{pair}_moran.csv")
    CO = pd.read_csv(f"{HERE}/stats/{pair}_comp.csv")
    F = pd.read_parquet(f"{HERE}/stats/{pair}_frac.parquet")
    prop, lin_niche, lin_n, cen = niches(pair, F)
    plats = sorted(NH.platform.unique())  # CosMx first
    pa, pb = plats
    mprop, mcorr = niches_matched(F, pa, pb)
    print(f"[{pair}] per-platform niches, matched centroid r: {np.round(mcorr, 2)} (median {np.median(mcorr):.2f})", flush=True)
    pd.DataFrame(dict(pair=pair, niche=range(K_NICHE), matched_centroid_r=mcorr)).to_csv(f"{HERE}/niche_matched_{pair}.csv", index=False)
    mpr = mprop.groupby(["block", "platform"]).mean()

    # aggregate to block x platform (identity for P1/P2)
    nh = platform_mean(NH, ["l1", "l2"], ["n1", "n2", "z", "log2oe"])
    mo = platform_mean(MO, ["gene"], ["moran_I", "p", "frac_detected"])
    mo["p"] = MO.groupby(["block", "platform", "gene"]).p.max().values  # conservative: significant in every run
    co = platform_mean(CO, ["lineage"], ["frac"])
    pr = prop.groupby(["block", "platform"]).mean()
    ln = lin_niche.groupby(["block", "platform", "lab"]).mean()
    lnn = lin_n.groupby(["block", "platform", "lab"]).min()

    ncell = CO.groupby(["block", "platform", "unit"]).n.sum().groupby(["block", "platform"]).mean().unstack()  # per-unit mean (P3 has several runs)
    partial = set(ncell.index[(ncell.max(1) / ncell.min(1)) > PARTIAL_RATIO])
    print(f"[{pair}] partial-coverage blocks (> {PARTIAL_RATIO}x cell-count ratio): {sorted(partial)}", flush=True)
    ncell.assign(ratio=ncell.max(1) / ncell.min(1)).to_csv(f"{HERE}/rep_{pair}_cell_counts.csv")
    rows = []
    blocks = sorted(set(nh[nh.platform == pa].block) & set(nh[nh.platform == pb].block))
    for b in blocks:
        g = lambda df, p: df[(df.block == b) & (df.platform == p)]
        r = dict(pair=pair, block=b, partial_section=b in partial, comparison="between-platform")
        r.update({f"nh_{k}": v for k, v in cmp_nhood(g(nh, pa), g(nh, pb)).items()})
        r.update({f"mo_{k}": v for k, v in cmp_moran(g(mo, pa), g(mo, pb)).items()})
        ca = g(co, pa).set_index("lineage").frac.reindex(LIN); cb = g(co, pb).set_index("lineage").frac.reindex(LIN)
        r.update({f"comp_{k}": v for k, v in cmp_vec(ca.values, cb.values).items()})
        r.update({f"niche_{k}": v for k, v in cmp_vec(pr.loc[(b, pa)].values, pr.loc[(b, pb)].values).items()})
        r.update({f"nicheM_{k}": v for k, v in cmp_vec(mpr.loc[(b, pa)].values, mpr.loc[(b, pb)].values).items()})
        # niche given lineage: removes composition, asks whether each lineage sits in the same niches
        rl = []
        for li in range(len(LIN)):
            if (b, pa, li) in ln.index and (b, pb, li) in ln.index and min(lnn[(b, pa, li)], lnn[(b, pb, li)]) >= 50:
                rl.append(cmp_vec(ln.loc[(b, pa, li)].values, ln.loc[(b, pb, li)].values)["tvd"])
        r["niche_given_lineage_mean_tvd"] = np.mean(rl) if rl else np.nan
        r["niche_given_lineage_n_lineages"] = len(rl)
        rows.append(r)

    # within-platform reference (P3: different runs/sections of one core on one platform)
    if pair == "P3":
        for (b, p), units in NH.groupby(["block", "platform"]).unit.unique().items():
            for u1, u2 in itertools.combinations(sorted(units), 2):
                r = dict(pair=pair, block=b, partial_section=False, comparison=f"within {p}", units=f"{u1} vs {u2}")
                r.update({f"nh_{k}": v for k, v in cmp_nhood(NH[NH.unit == u1], NH[NH.unit == u2]).items()})
                r.update({f"mo_{k}": v for k, v in cmp_moran(MO[MO.unit == u1], MO[MO.unit == u2]).items()})
                r.update({f"comp_{k}": v for k, v in cmp_vec(CO[CO.unit == u1].frac.values, CO[CO.unit == u2].frac.values).items()})
                r.update({f"niche_{k}": v for k, v in cmp_vec(prop.loc[(b, p, u1)].values, prop.loc[(b, p, u2)].values).items()})
                r.update({f"nicheM_{k}": v for k, v in cmp_vec(mprop.loc[(b, p, u1)].values, mprop.loc[(b, p, u2)].values).items()})
                rows.append(r)
    per = pd.DataFrame(rows)
    per.to_csv(f"{HERE}/rep_{pair}_per_block.csv", index=False)

    # across blocks: does each feature's between-block ranking replicate? (needs >= 5 blocks to mean much)
    acc = []
    def across(df, keys, col, feat, filt=None):
        w = df.pivot_table(index=["block"] + keys, columns="platform", values=col).dropna()
        if filt is not None:
            w = w[filt(w.index)]
        for k, gdf in w.groupby(level=list(range(1, 1 + len(keys)))):
            if len(gdf) >= 4:
                acc.append(dict(pair=pair, stat=feat, feature=k if isinstance(k, str) else " | ".join(map(str, k)),
                                n_blocks=len(gdf), r=r_(gdf[pa].values, gdf[pb].values),
                                rho=r_(gdf[pa].values, gdf[pb].values, spearmanr)))
    nh_ok = nh[(nh[["n1", "n2"]] >= MIN_LIN).all(1)]
    across(nh_ok, ["l1", "l2"], "log2oe", "nhood_log2oe")
    across(mo[mo.frac_detected >= MIN_DET], ["gene"], "moran_I", "moran_I")
    across(co, ["lineage"], "frac", "composition")
    pl = pr.stack().rename("prop").reset_index().rename(columns={"level_2": "niche"})
    pl["niche"] = pl["niche"].map(lambda i: f"N{i} {cen.name[i]}")
    across(pl, ["niche"], "prop", "niche_prop")
    pd.DataFrame(acc).to_csv(f"{HERE}/rep_{pair}_across_blocks.csv", index=False)
    print(f"[{pair}] blocks {len(blocks)}; niches:\n{cen.round(2).to_string()}", flush=True)
    return per, pd.DataFrame(acc)


def mmp9_P1():
    d = pd.read_csv(TAB)
    d = d[(d.cohort == "C2") & d.panel.isin(["CosMx6K", "Xenium5K"]) & (d.subset == "all")]
    w = d.pivot_table(index=["geneset", "covars", "anchor", "patient"], columns="panel", values=["partial_r_real", "z_partial"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    w = w.reset_index()
    w["sign_agree"] = np.sign(w.partial_r_real_CosMx6K) == np.sign(w.partial_r_real_Xenium5K)
    w["partial_section"] = w.patient == "I0380"
    w.to_csv(f"{HERE}/rep_P1_mmp9_ifng.csv", index=False)
    print(w[(w.anchor == "MMP9")].round(3).to_string(), flush=True)
    # per block, across the 13 anchors (MMP9, crypt niche, 6 myeloid + 5 stromal matched anchors)
    s = (w.groupby(["geneset", "covars", "patient"])
           .apply(lambda g: pd.Series(dict(n_anchors=len(g), r_partial=r_(g.partial_r_real_CosMx6K.values, g.partial_r_real_Xenium5K.values),
                                           sign_agree=g.sign_agree.mean()))).reset_index())
    s.to_csv(f"{HERE}/rep_P1_mmp9_ifng_anchor_corr.csv", index=False)
    print(s.round(3).to_string(), flush=True)


if __name__ == "__main__":
    assert abs(cmp_vec([1, 0], [0, 1])["tvd"] - 1) < 1e-12
    assert sig_overlap(np.array([3., -3, 0]), np.array([3., 3, 0]), np.array([1, 1, 0], bool), np.array([1, 1, 0], bool))[0] == 0.5
    summ = []
    for pair in sys.argv[1:]:
        per, acc = run(pair)
        cols = [c for c in per.columns if per[c].dtype.kind in "fi" and c != "partial_section"]
        for (comp, part), g in per.groupby(["comparison", "partial_section"]):
            summ.append(dict(pair=pair, comparison=comp, partial_section=part, n=len(g), **g[cols].median().round(3).to_dict()))
        for st, g in acc.groupby("stat"):
            summ.append(dict(pair=pair, comparison=f"across blocks: {st}", n=len(g),
                             across_median_r=g.r.median(), across_frac_r_gt0=(g.r > 0).mean(), across_n_blocks=g.n_blocks.median()))
    pd.DataFrame(summ).to_csv(f"{HERE}/rep_summary.csv", index=False)
    if "P1" in sys.argv[1:]:
        mmp9_P1()

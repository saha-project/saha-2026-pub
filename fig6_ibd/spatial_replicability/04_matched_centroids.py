"""Per-platform niche centroids, matched across platforms (same fit as 03_replicate.niches_matched: per-platform
k-means k = 7 on <= 20k cells per unit, random_state 0; Hungarian matching on centroid correlation).
03_replicate.py saved only the matched r; this writes the centroids themselves for plotting (Figure 6F, S6).
usage: python 04_matched_centroids.py P1 P2 P3  ->  niche_matched_centroids_<pair>.csv (long: niche, platform, lineage, value, r)"""
import sys
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

HERE = __file__.rsplit("/", 1)[0]
LIN = ["Epithelial", "Mesenchymal", "Endothelial", "Myeloid", "T/NK", "B", "Plasma", "Neuron"]
K = 7

for pair in sys.argv[1:]:
    F = pd.read_parquet(f"{HERE}/stats/{pair}_frac.parquet")
    pa, pb = sorted(F.platform.unique())  # CosMx first
    cen = {}
    for p in (pa, pb):
        Fp = F[F.platform == p]
        fit = Fp.groupby("unit", group_keys=False).apply(lambda d: d.sample(min(len(d), 20000), random_state=0))
        km = KMeans(K, n_init=10, random_state=0).fit(fit[LIN].to_numpy())
        share = pd.Series(km.predict(Fp[LIN].to_numpy())).value_counts(normalize=True).reindex(range(K), fill_value=0)
        cen[p] = (km.cluster_centers_, share.values)
    C = np.corrcoef(cen[pa][0], cen[pb][0])[:K, K:]
    ia, ib = linear_sum_assignment(-C)
    ref = pd.read_csv(f"{HERE}/niche_matched_{pair}.csv").matched_centroid_r.values
    assert np.allclose(C[ia, ib], ref, atol=1e-3), (C[ia, ib], ref)  # same fit as 03_replicate.py
    rows = []
    for n, (i, j) in enumerate(zip(ia, ib)):
        for p, k in ((pa, i), (pb, j)):
            rows += [dict(pair=pair, niche=n, platform=p, lineage=l, value=v, share=cen[p][1][k], r=C[i, j])
                     for l, v in zip(LIN, cen[p][0][k])]
    pd.DataFrame(rows).to_csv(f"{HERE}/niche_matched_centroids_{pair}.csv", index=False)
    print(pair, np.round(C[ia, ib], 3))

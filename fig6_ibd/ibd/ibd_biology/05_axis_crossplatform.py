"""PRE-STATED follow-up (rule written before running): epithelial inflammation score as a continuous disease axis,
cross-platform so that no technical artefact is shared between predictor and outcome.

Score (fixed): UP_EPI composite = mean control-adjusted epithelial pseudobulk expression of the epithelium-intrinsic genes
on each panel (03_epithelial.py, set 'all', epi_composites.csv):
  CosMx 1K  LCN2 REG1A CXCL5 CXCL8 SAA1/2 DMBT1 CEACAM6 OLFM4        Xenium 377  CXCL2 CXCL6 DMBT1 CFB SERPINB3
Units: the 16 cohort 2 blocks (same block on both platforms, serial sections). Primary analysis tissue-centred (score and
outcome each minus their tissue mean); secondary rectum only (10 blocks, uncentred).
Directions: S377 -> outcome measured on CosMx 1K;  S1K -> outcome measured on Xenium 377.
Outcomes (fixed in advance):
  (a) plasma IgG share, CosMx 1K only (marker-defined, thinned; iso_units.csv; blocks with >= 20 plasma cells), logit.
      Only the S377 -> 1K direction exists (Xenium has no Ig probes); S1K -> 1K reported as same-platform, descriptive.
  (b) composition CLR (pseudocount 0.5) over 6 lineages: Epithelial, Plasma, Myeloid, T/NK, B, Stromal (=Mesenchymal +
      Endothelial + Neuron); each platform's own labels (disease_replication/unit_comp.csv, fine scheme).
  (c) co-localization log2 O/E within 30 um vs 100 label permutations (disease_replication/unit_nhood.csv, fine scheme):
      Epithelial~Plasma, Epithelial~Myeloid, Epithelial~T/NK.
Statistic: Spearman rho per outcome x direction. BH within each outcome family (a: 1 test; b: 6; c: 3) and direction.
REPLICATION RULE: an outcome replicates if rho has the same sign in both cross-platform directions with BH q < 0.05 in
at least one (tissue-centred, all blocks). For (a), where only one cross-platform direction exists, it replicates if
q < 0.05 in S377 -> 1K. Rectum-only and same-platform correlations are reported but do not count.
Descriptive add-on (no tests): cohort 1 (CosMx 6K) and healthy reference (1K) placed on the axis. 1K: cohort 2 blocks and
healthy donors on the 1K UP_EPI score, z vs healthy (mean, SD of the 4 donors). 6K vs 1K: cohort 1 patients and healthy on
the shared-gene score (LCN2 CXCL5 CXCL8 DMBT1 CEACAM6 OLFM4), z vs healthy. 6K/5K rectum blocks: raw score only.
Outputs: axis_tests.csv, axis_block_values.csv, axis_placement.csv
"""
import os
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DR = os.path.join(os.path.dirname(HERE), "disease_replication")
DS = {"C2_CosMx1K": "1K", "C2_Xenium377": "377"}

C = pd.read_csv(f"{HERE}/epi_composites.csv")
C = C[(C.set == "all") & (C.gene == "[UP_EPI]")]
score = {p: C[(C.dataset == d) & (C.scope == p)].set_index("unit").adj for d, p in DS.items()}
tissue = C[C.dataset == "C2_CosMx1K"].set_index("unit").tissue
state = C[C.dataset == "C2_CosMx1K"].set_index("unit").state

unit_of = lambda b, t: b.split("_")[0] + "_" + t
comp = pd.read_csv(f"{DR}/unit_comp.csv")
comp = comp[(comp.scheme == "fine") & comp.dataset.isin(DS)].copy()
comp["unit"] = [unit_of(b, t) for b, t in zip(comp.block, comp.tissue)]
comp["lin"] = comp.lineage.replace({"Mesenchymal": "Stromal", "Endothelial": "Stromal", "Neuron": "Stromal"})
cnt = comp.groupby(["dataset", "unit", "lin"]).n.sum().unstack()[["Epithelial", "Plasma", "Myeloid", "T/NK", "B", "Stromal"]]
L = np.log(cnt + 0.5)
clr = L.sub(L.mean(1), axis=0)
nh = pd.read_csv(f"{DR}/unit_nhood.csv")
nh = nh[(nh.scheme == "fine") & nh.dataset.isin(DS) & (nh.l1 == "Epithelial") & nh.l2.isin(["Plasma", "Myeloid", "T/NK"])].copy()
nh["unit"] = [unit_of(b, t) for b, t in zip(nh.block, nh.tissue)]
nhw = nh.pivot_table(index=["dataset", "unit"], columns="l2", values="log2oe")
iso = pd.read_csv(f"{HERE}/iso_units.csv")
iso = iso[(iso.dataset == "C2_CosMx1K") & (iso.definition == "marker") & (iso.version == "thin") & (iso.n_pc >= 20)].set_index("unit")
igg = np.log(iso.igg_share / (1 - iso.igg_share))

# outcome tables per platform: unit x outcome
OUT = {}
for d, p in DS.items():
    o = clr.loc[d].add_prefix("CLR_")
    o = o.join(nhw.loc[d].rename(columns=lambda c: f"OE_Epithelial~{c}"))
    if p == "1K":
        o["IgG_share_logit"] = igg
    OUT[p] = o
FAM = {"a": ["IgG_share_logit"], "b": [f"CLR_{l}" for l in ["Epithelial", "Plasma", "Myeloid", "T/NK", "B", "Stromal"]],
       "c": [f"OE_Epithelial~{l}" for l in ["Plasma", "Myeloid", "T/NK"]]}

V = pd.DataFrame({"tissue": tissue, "state": state, "S1K": score["1K"], "S377": score["377"]})
for p, o in OUT.items():
    V = V.join(o.add_suffix(f"@{p}"))
V.to_csv(f"{HERE}/axis_block_values.csv")


def rho(x, y, mode):
    d = pd.DataFrame({"x": x, "y": y, "t": tissue}).dropna()
    if mode == "centred":
        d[["x", "y"]] = d[["x", "y"]] - d.groupby("t")[["x", "y"]].transform("mean")
    elif mode == "rectum":
        d = d[d.t == "Rectum"]
    r = stats.spearmanr(d.x, d.y)
    return len(d), r.statistic, r.pvalue


rows = []
for fam, outs in FAM.items():
    for o in outs:
        for sname, oplat, kind in (("S377", "1K", "cross"), ("S1K", "377", "cross"), ("S1K", "1K", "same"), ("S377", "377", "same")):
            if o not in OUT[oplat]:
                continue
            for mode in ("centred", "rectum"):
                n, r, pv = rho(V[sname], OUT[oplat][o], mode)
                rows.append(dict(family=fam, outcome=o, direction=f"{sname}->{oplat}", kind=kind, mode=mode, n=n, rho=r, p=pv))
T = pd.DataFrame(rows)
T["q"] = np.nan
for _, g in T.groupby(["family", "direction", "mode"]):
    T.loc[g.index, "q"] = stats.false_discovery_control(g.p, method="bh")
T.to_csv(f"{HERE}/axis_tests.csv", index=False)

pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
X = T[T.kind == "cross"].pivot_table(index=["family", "outcome"], columns=["mode", "direction"], values=["rho", "q"])
print(X.round(3).to_string())
print("\nsame-platform (descriptive, centred):")
print(T[(T.kind == "same") & (T["mode"] == "centred")][["outcome", "direction", "n", "rho", "p"]].round(3).to_string(index=False))
verdict = []
for fam, outs in FAM.items():
    for o in outs:
        s = T[(T.outcome == o) & (T.kind == "cross") & (T["mode"] == "centred")]
        if fam == "a":
            ok = (s.q < 0.05).any()
        else:
            ok = (np.sign(s.rho).nunique() == 1) and len(s) == 2 and (s.q < 0.05).any()
        verdict.append(dict(family=fam, outcome=o, rhos=" / ".join(f"{d}: {r:+.2f} (q {q:.3f})" for d, r, q in zip(s.direction, s.rho, s.q)),
                            replicates=ok))
VV = pd.DataFrame(verdict)
print("\nVERDICT (tissue-centred, cross-platform)\n" + VV.to_string(index=False))

# ---- descriptive placement of cohort 1, healthy and the 6K/5K blocks ----
E = pd.read_csv(f"{HERE}/epi_composites.csv")
E = E[(E.set == "all") & (E.gene == "[UP_EPI]")]
pl = []
for scope, sets in (("1K", ["H_CosMx1K", "C2_CosMx1K"]), ("C1", ["H_CosMx1K", "C1_CosMx6K"])):
    s = E[(E.scope == scope) & E.dataset.isin(sets)].copy()
    h = s[s.dataset == "H_CosMx1K"].adj
    s["z_vs_healthy"] = (s.adj - h.mean()) / h.std(ddof=1)
    pl.append(s.assign(score_scope=scope))
for scope in ("6K", "5K"):
    pl.append(E[E.scope == scope].assign(score_scope=scope, z_vs_healthy=np.nan))
P = pd.concat(pl)[["score_scope", "dataset", "unit", "tissue", "state", "adj", "z_vs_healthy"]]
P.to_csv(f"{HERE}/axis_placement.csv", index=False)
print("\nPLACEMENT (UP_EPI; z vs healthy donors where on a shared score)")
print(P.groupby(["score_scope", "dataset", "tissue", "state"]).agg(n=("unit", "size"), adj_median=("adj", "median"),
      z_median=("z_vs_healthy", "median"), z_min=("z_vs_healthy", "min"), z_max=("z_vs_healthy", "max")).round(2).to_string())
print(P[P.score_scope.isin(["6K", "5K"])].round(2).to_string(index=False))

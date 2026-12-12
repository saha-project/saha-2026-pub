"""Cross-platform identity with patients as the unit (Referee 2 M3), 2026-11-23. Local, read-only.

Profiles exactly as D_platform/scripts/02_analyze.py section 2c: pooled counts per (acquisition, core) on the
shared genes, log1p(CP10k), centred per gene within the TMA / cohort group; correlation matrix between a CosMx and a
Xenium acquisition (CosMx vs Xenium pairs only). Patient map: release manifest donor_id.
Scoring, per query core in each comparison
  core      top-1 match is the same core (as published; a sibling core of the same patient counts as a miss)
  patient   top-1 match is any core of the same patient
  excl-sib  sibling cores of the same patient removed from the candidate set, then core top-1
  patient-pooled  counts summed over each patient's cores before profiling; one profile per patient
Units: each comparison's per-core hits are averaged over comparisons per core, then over cores per patient, so each
patient counts once. Effect size: mean (hit - chance) over patients, and mean margin (matched r - mean unmatched r);
95% CIs by bootstrap over patients (10,000). Exact test: per-comparison permutation of the candidate labels (10,000),
statistic = patient-averaged hit rate.
Cohort 2 = IBD_PD_A1 (16 blocks, 11 patients; 1K vs 377; within-tissue and pooled-over-tissue centring) and IBD_PD_A2
(4 blocks, 4 patients; 6K vs 377/5K/Colon). Healthy = APE_A9, ILE_A1, PANC_A1 (21 cores... prostate has one core and is
not testable). Outputs: outputs/identity_per_comparison.csv, outputs/identity_summary.csv
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
import glob, itertools, os
from pathlib import Path
import numpy as np, pandas as pd

A = Path(f"{SAHA_DATA_DIR}/analysis")
D = A / "D_platform"; O = A / "J_referee2/outputs"
MAN = Path(f"{SAHA_DATA_DIR}/manuscript/tables/release_manifest/release_manifest.csv")
PLAT = {"1K": "cosmx", "6K": "cosmx", "377": "xenium", "5K": "xenium", "Colon": "xenium"}
PAIRS = [("1K", "377"), ("6K", "377"), ("6K", "5K"), ("6K", "Colon")]
meas = pd.read_csv(D / "source_data/all/1_measurements.csv")
pbs = {os.path.basename(f)[3:-8]: pd.read_parquet(f) for f in glob.glob(str(D / "extract/pb_*.parquet"))}
man = pd.read_csv(MAN)
patient = man.drop_duplicates("unit_id").set_index("unit_id").donor_id
meas["patient"] = meas.donor_core.map(patient)
assert meas.patient.notna().all(), meas[meas.patient.isna()].donor_core.unique()
# shared genes per cohort, as the published per-cohort runs of 02_analyze.py (healthy 121, cohort 2 119 for 1K/377)
genes_by = {"healthy": {}, "cohort2": {}}
for s, p in meas.groupby("sample_id").panel.first().items():
    gc = genes_by["cohort2" if "IBD_PD" in s else "healthy"]
    gc[p] = gc.get(p, set(pbs[s].columns[1:])) & set(pbs[s].columns[1:])
GROUP = {"APE_A9": "APE_A9", "ILE_A1": "ILE_A1", "PANC_A1": "PANC_A1", "IBD_PD_A1": "IBD_A1", "IBD_PD_A2": "IBD_A2"}
meas["group"] = [next((v for k, v in GROUP.items() if k in s), "other") for s in meas.sample_id]
meas["acq"] = meas.panel + ":" + meas.run_id.astype(str)
COHORT = {"APE_A9": "healthy", "ILE_A1": "healthy", "PANC_A1": "healthy", "IBD_A1": "cohort2", "IBD_A2": "cohort2"}


def profiles(d, genes, unit):
    P = pd.DataFrame({u: sum(pbs[s].loc[c, genes].astype(float) for s, c in zip(dd.sample_id, dd.donor_core))
                      for u, dd in d.groupby(unit)}).T
    return np.log1p(P.div(P.sum(1), axis=0) * 1e4)


comps = []  # (group, subset label, acq_a, acq_b, R (DataFrame), unit)
for grp in ["APE_A9", "ILE_A1", "PANC_A1", "IBD_A1", "IBD_A2"]:
    m = meas[meas.group == grp]
    subsets = [("all", m)]
    if grp == "IBD_A1":
        subsets = [(f"within {o}", mm) for o, mm in m.groupby("organ")] + [("pooled tissues", m)]
    for lab, mm in subsets:
        for a1, a2 in itertools.combinations(sorted(mm.acq.unique()), 2):
            p1, p2 = a1.split(":")[0], a2.split(":")[0]
            if (p2, p1) in PAIRS:
                a1, a2, p1, p2 = a2, a1, p2, p1
            if (p1, p2) not in PAIRS:
                continue
            genes_of = genes_by[COHORT[grp]]; g = sorted(genes_of[p1] & genes_of[p2])
            for unit in ["donor_core", "patient"]:
                Pa, Pb = profiles(mm[mm.acq == a1], g, unit), profiles(mm[mm.acq == a2], g, unit)
                Pa, Pb = Pa - Pa.mean(), Pb - Pb.mean()  # centred over all cores of the acquisition, as 02_analyze 2c
                common = sorted(set(Pa.index) & set(Pb.index))
                if len(common) < 3:
                    continue
                Pa, Pb = Pa.loc[common], Pb.loc[common]
                R = pd.DataFrame(np.corrcoef(Pa.values, Pb.values)[:len(common), len(common):], index=common, columns=common)
                comps.append((grp, lab, a1, a2, R, unit))
                if unit == "donor_core": print(grp, lab, a1, a2, len(g), len(common), round(float((R.values.argmax(1) == np.arange(len(common))).mean()), 3))


def score(R, unit, perm=None):
    """Per query row: hits under each rule, chance, margin. perm permutes candidate (column) labels."""
    rows, cols = R.index.to_numpy(), R.columns.to_numpy()
    cl = cols if perm is None else cols[perm]
    V = R.values
    out = []
    for i, q in enumerate(rows):
        pq = patient[q] if unit == "donor_core" else q
        pc = np.array([patient[c] if unit == "donor_core" else c for c in cl])
        top = cl[V[i].argmax()]
        sib = (pc == pq) & (cl != q)
        Vx = np.where(sib, -np.inf, V[i])
        d = dict(query=q, patient=pq, hit_core=float(top == q), hit_patient=float(pc[V[i].argmax()] == pq),
                 hit_exclsib=float(cl[Vx.argmax()] == q), chance_core=1 / len(cl), chance_patient=(pc == pq).mean(),
                 chance_exclsib=1 / (len(cl) - sib.sum()),
                 margin=V[i][cl == q][0] - V[i][cl != q].mean())
        out.append(d)
    return pd.DataFrame(out)


per = []
for k, (grp, lab, a1, a2, R, unit) in enumerate(comps):
    s = score(R, unit).assign(comp=k, group=grp, subset=lab, acq_a=a1, acq_b=a2, unit=unit, cohort=COHORT[grp], n=len(R))
    per.append(s)
per = pd.concat(per, ignore_index=True)
per.to_csv(O / "identity_per_comparison.csv", index=False)


def summarise(d, rule, rng, nboot=10000):
    """Patient-level mean of (hit - chance) and margin, bootstrap CI over patients."""
    core_lvl = d.groupby(["patient", "query"])[[f"hit_{rule}", f"chance_{rule}", "margin"]].mean()
    pat = core_lvl.groupby("patient").mean()
    diff = (pat[f"hit_{rule}"] - pat[f"chance_{rule}"]).values; mar = pat.margin.values
    bi = rng.integers(0, len(pat), (nboot, len(pat)))
    return dict(patients=len(pat), cores=d["query"].nunique(), comparisons=d.comp.nunique(),
                hit_rate=pat[f"hit_{rule}"].mean(), chance=pat[f"chance_{rule}"].mean(),
                ratio=pat[f"hit_{rule}"].mean() / pat[f"chance_{rule}"].mean(),
                excess=diff.mean(), excess_lo=np.percentile(diff[bi].mean(1), 2.5), excess_hi=np.percentile(diff[bi].mean(1), 97.5),
                margin=mar.mean(), margin_lo=np.percentile(mar[bi].mean(1), 2.5), margin_hi=np.percentile(mar[bi].mean(1), 97.5))


def perm_p(sel, rule, rng, nperm=10000):
    """Permutation P for the patient-averaged hit rate (candidate labels permuted per comparison)."""
    obs = per[per.comp.isin(sel)].groupby(["patient", "query"])[f"hit_{rule}"].mean().groupby("patient").mean().mean()
    null = np.empty(nperm)
    for b in range(nperm):
        d = pd.concat([score(comps[k][4], comps[k][5], rng.permutation(len(comps[k][4]))).assign(comp=k) for k in sel])
        null[b] = d.groupby(["patient", "query"])[f"hit_{rule}"].mean().groupby("patient").mean().mean()
    return (1 + (null >= obs).sum()) / (nperm + 1)


rng = np.random.default_rng(0)
rows = []
sets = {  # name -> (filter on comps, rules)
    "healthy, core unit (published metric)": (lambda c: COHORT[c[0]] == "healthy" and c[5] == "donor_core", ["core", "patient", "exclsib"]),
    "healthy, patient-pooled profiles": (lambda c: COHORT[c[0]] == "healthy" and c[5] == "patient", ["core"]),
    "PANC only, core unit": (lambda c: c[0] == "PANC_A1" and c[5] == "donor_core", ["core", "patient", "exclsib"]),
    "PANC only, patient-pooled": (lambda c: c[0] == "PANC_A1" and c[5] == "patient", ["core"]),
    "cohort 2 A1, within tissue (16 blocks)": (lambda c: c[0] == "IBD_A1" and c[1].startswith("within") and c[5] == "donor_core", ["core"]),
    "cohort 2 A1, pooled tissues (16 blocks)": (lambda c: c[0] == "IBD_A1" and c[1] == "pooled tissues" and c[5] == "donor_core", ["core", "patient", "exclsib"]),
    "cohort 2 A1, pooled tissues, patient-pooled (11)": (lambda c: c[0] == "IBD_A1" and c[1] == "pooled tissues" and c[5] == "patient", ["core"]),
    "cohort 2 A2 (4 blocks, 4 run pairs)": (lambda c: c[0] == "IBD_A2" and c[5] == "donor_core", ["core"]),
    "cohort 2 A1 within tissue + A2": (lambda c: c[5] == "donor_core" and (c[0] == "IBD_A2" or (c[0] == "IBD_A1" and c[1].startswith("within"))), ["core"]),
}
for name, (f, rules) in sets.items():
    sel = [k for k, c in enumerate(comps) if f(c)]
    d = per[per.comp.isin(sel)]
    for rule in rules:
        r = dict(analysis=name, rule=rule, **summarise(d, rule, rng), perm_p=perm_p(sel, rule, rng, 2000))
        # published-style number: mean of per-comparison top-1 accuracy
        r["mean_of_comparisons"] = d.groupby("comp")[f"hit_{rule}"].mean().mean()
        r["hits_total"] = f"{int(d[f'hit_{rule}'].sum())}/{len(d)}"
        rows.append(r); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
S = pd.DataFrame(rows); S.round(4).to_csv(O / "identity_summary.csv", index=False)

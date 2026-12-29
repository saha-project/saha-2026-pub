"""P5/P6/P8/P10: per-section IFN-gamma field z for the MMP9 (recruitment) and
crypt-niche (exclusion) axes, for every dataset x gene set x covariate model.

Output: tables/field_axes_per_section.csv  (one row per section x anchor x config)
"""
from __future__ import annotations
import os, sys, time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ifng_core as core

B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = {}

CONFIGS = []  # (dataset, subset, geneset)
for ds in ["C2_CosMx6K", "C2_Xenium5K"]:
    CONFIGS += [(ds, "all", "full"), (ds, "all", "shared1k")]
CONFIGS += [("C1_CosMx6K", "nature", "full"), ("C1_CosMx6K", "nature", "shared1k"),
            ("C1_CosMx6K", "all", "full"), ("C1_CosMx6K", "all", "shared1k"),
            ("C2_CosMx1K", "all", "shared1k"), ("SAHA_H_CosMx1K", "all", "shared1k")]
# P9 follow-up: drop smooth-muscle-lineage cells (muscularis / myofibroblast labels)
SMC = {"Smooth_Muscle", "Smooth muscle", "Myofibroblast"}
CONFIGS += [("C2_CosMx6K", "noSMC", "full"), ("C2_Xenium5K", "noSMC", "full"),
            ("C1_CosMx6K", "noSMC", "full"), ("C1_CosMx6K", "noSMC", "shared1k"),
            ("C2_CosMx1K", "noSMC", "shared1k"), ("SAHA_H_CosMx1K", "noSMC", "shared1k")]


NOMES = [c for c in core.CT_COVARS if c != "Mesenchymal"]
COVARS = {"pan": None, "pan+composition": core.CT_COVARS, "pan+composition_noMes": NOMES}


def load(ds, subset):
    # ponytail: each spawned worker reads the small parquet caches itself (fork + Accelerate crashes on macOS)
    if (ds, subset) not in DATA:
        d = pd.read_parquet(f"{B}/cache/{ds}.parquet")
        DATA[(ds, "all")] = d
        DATA[(ds, "nature")] = d[d.in_nature_subsample]
        DATA[(ds, "noSMC")] = d[~d.ct_minor.isin(SMC)]
    return DATA[(ds, subset)]


def job(args):
    ds, subset, gs, sec, comp = args
    sub = load(ds, subset)
    sub = sub[sub.section == sec]
    rows, _ = core.section_axes(sub, core.GENESETS[gs], seed_key=f"{ds}|{subset}|{sec}",
                                composition=COVARS[comp])
    meta = sub.iloc[0]
    for r in rows:
        r.update(dataset=ds, cohort=meta.cohort, platform=meta.platform, panel=meta.panel,
                 subset=subset, geneset=gs, covars=comp,
                 section=sec, patient=meta.patient, state=meta.state, tissue=meta.tissue,
                 disease=meta.disease)
    return rows


if __name__ == "__main__":
    jobs = []
    for ds, subset, gs in CONFIGS:
        for sec in load(ds, subset).section.unique():
            for comp in COVARS:
                jobs.append((ds, subset, gs, sec, comp))
    print(f"[02] {len(jobs)} jobs", flush=True)
    t0, out = time.time(), []
    with ProcessPoolExecutor(10, mp_context=mp.get_context("spawn")) as ex:
        for i, rows in enumerate(ex.map(job, jobs, chunksize=1)):
            out += rows
            if i % 20 == 0:
                print(f"  {i}/{len(jobs)}  {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(out)
    suffix = "" if core.N_PERM == 50 else f"_perm{core.N_PERM}"
    df.to_csv(f"{B}/tables/field_axes_per_section{suffix}.csv", index=False)
    print(f"[02] wrote {len(df)} rows in {time.time()-t0:.0f}s")

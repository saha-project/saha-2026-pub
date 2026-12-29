"""Table S1: acquisitions, cells and donors per organ, with per-organ sex and age-group counts.
Sources (read-only): saha-data-access data/ (v1), data/v2/ (prostate depth tier), private/donors.registered.parquet
(sex, age group; aggregated here, never per donor), F_pbmc/tables (all PBMC STAMP CosMx spots, per flow cell).
Output: TableS1.xlsx next to this script. Rerun, don't edit the xlsx by hand."""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
from pathlib import Path
import pandas as pd

ML = Path(f"{SAHA_DATA_DIR}")
DA = ML / "saha-data-access"
PB = ML / "analysis/F_pbmc/tables"
OUT = Path(__file__).with_name("TableS1.xlsx")
NR = "n.r."

# ---- acquisitions
v1 = pd.read_parquet(DA / "data/samples.parquet").assign(release="v1")
v2 = pd.read_parquet(DA / "data/v2/samples.parquet").assign(release="v2-preview", condition=NR)
cols = ["release", "sample_id", "organ", "condition", "platform", "assay_type", "panel_name", "panel_plex", "n_cells"]
ref = pd.read_csv(PB / "cosmx_spot_qc.csv").assign(flowcell=lambda d: d.spot.str[0])  # all 36 spots, 12 per flow cell
pbmc = (ref.groupby("flowcell").agg(n_cells=("n_cells", "sum"), n_spots=("spot", "size")).reset_index()
        .assign(release="pbmc-stamp", sample_id=lambda d: "PBMC STAMP flow cell " + d.flowcell, organ="PBMC",
                condition="healthy", platform="cosmx", assay_type="rna", panel_name="19K", panel_plex=19000))
acq = pd.concat([v1[cols], v2[cols], pbmc[cols + ["n_spots"]]], ignore_index=True)

# ---- donors (v1: one id per patient; registered tier for sex / age group)
dn = pd.read_parquet(DA / "private/donors.registered.parquet")
dn = dn[dn.in_release].drop_duplicates("donor_id")
dn["sex"] = dn.sex.replace({"unknown": NR}).fillna(NR)
dn["age_group"] = dn.age_group.fillna(NR)
by = lambda c, vals: pd.crosstab(dn.organ, dn[c]).reindex(columns=vals, fill_value=0).add_prefix(f"{c}: ")
# donors with any tissue from the organ (public donor table; 5 cohort 2 patients give ileum + rectum)
dall = pd.read_parquet(DA / "data/donors.parquet")
wt = dall[dall.in_release].groupby("organ").donor_id.nunique().rename("donors with tissue")
summ = (acq[acq.release == "v1"].groupby("organ").agg(acquisitions=("sample_id", "size"), cells=("n_cells", "sum"))
        .join(dn.groupby("organ").donor_id.nunique().rename("donors"))
        .join(wt)
        .join(pd.crosstab(dn.organ, dn.condition).add_prefix("donors, "))
        .join(by("sex", ["F", "M", NR])).join(by("age_group", ["pediatric", "adult", "elderly", NR]))
        .fillna(0).astype(int).reset_index().assign(release="v1"))
extra = pd.DataFrame([
    dict(release="v2-preview", organ="prostate", acquisitions=len(v2), cells=int(v2.n_cells.sum()), donors=7),  # patients: 3 on A2, 4 on A3 (lead's TMA case list)
    dict(release="pbmc-stamp", organ="PBMC", acquisitions=len(pbmc), cells=int(pbmc.n_cells.sum()), donors=ref.donor.nunique())])
summ = pd.concat([summ, extra], ignore_index=True)
summ = summ[["release"] + [c for c in summ.columns if c != "release"]]
tot = {"release": "total", "organ": "", "acquisitions": summ.acquisitions.sum(), "cells": summ.cells.sum(),
       "donors": summ.donors.sum()}  # v1 donor ids are per patient, each assigned to one organ here so the column sums to 86
summ = pd.concat([summ, pd.DataFrame([tot])], ignore_index=True)
summ["donors with tissue"] = summ["donors with tissue"].fillna(summ.donors).astype("Int64").astype(object).where(summ.release != "total", "")
demo = [c for c in summ.columns if c.startswith(("donors, ", "sex: ", "age_group: "))]
summ.loc[summ.release == "pbmc-stamp", "donors, normal"] = summ.loc[summ.release == "pbmc-stamp", "donors"]  # healthy donors
summ[demo] = summ[demo].astype(object).where(summ[demo].notna(), NR)
summ.loc[summ.release == "total", demo] = ""
summ[demo] = summ[demo].map(lambda v: int(v) if isinstance(v, float) else v)

notes = pd.DataFrame({"note": [
    "Donors: v1 counts distinct SAHA_D identifiers (one per patient), each patient assigned to one organ so that the column sums to the v1 total of 86 patients. "
    "'Donors with tissue' counts every patient with tissue from that organ: five patients of the independent IBD cohort have both an ileum and a rectum block and are counted under ileum in 'donors' "
    "but under both organs in 'donors with tissue' (rectum 14 = 13 IBD + 1 healthy).",
    "Sex and age group are aggregated from the registered access tier; per-donor values are available on registered access. "
    "n.r., not recorded or not shared (independent IBD cohort demographics were not shared with SAHA; whole-transcriptome prostate and PBMC demographics are not yet linked).",
    "Whole-transcriptome prostate sections: 2 TMA slides, 69 cores from 7 patients (31 cores from 3 patients on A2, 38 from 4 on A3); condition and demographics n.r. in the release tables.",
    "PBMC STAMP: 36 spots (12 per flow cell) from 9 healthy adult donors on 3 CosMx WTx flow cells; 20 of the spots form the reference analyzed in the paper.",
    "Generated by build_table_s1.py from the release tables."]})

# self-check against the headline numbers
assert int(wt.sum()) - 5 == 86  # check: exactly 5 patients span two organs
assert dn.donor_id.nunique() == 86 and len(v1) == 126 and int(v1.n_cells.sum()) == 12_408_790
assert len(acq) == 135 and round(acq.n_cells.sum() / 1e6, 1) == 17.3 and tot["donors"] == 102, (len(acq), acq.n_cells.sum(), tot)

with pd.ExcelWriter(OUT) as w:
    summ.to_excel(w, sheet_name="Summary by organ", index=False)
    acq.to_excel(w, sheet_name="Acquisitions", index=False)
    notes.to_excel(w, sheet_name="Notes", index=False)
print(summ.to_string(index=False)); print("wrote", OUT)

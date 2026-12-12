"""Release accounting manifest for the SAHA resource manuscript (2026-11-19).

One row per measurement = (acquisition x biological unit):
  v1 breadth tier : acquisition x donor core   (zenodo/measurements.csv; 330 rows)
  depth tier (v2) : acquisition x TMA slide    (per-core cells are per platform in E_pros_depth; cores listed in notes)
  PBMC STAMP      : flow cell x spot           (F_pbmc/tables/cosmx_spot_qc.csv; 36 spots)
Recomputes every headline total in the manuscript and asserts it, and writes the reconciliation against the public
homepage and gallery. Read-only on all sources. Outputs (next to this script, in release_manifest/):
  release_manifest.csv   measurement-level manifest
  release_accounting.md  headline totals, unit definitions, reconciliation
Internal PBMC set/group names are dropped on purpose (public-facing naming rule).
Rerun; don't edit outputs by hand.
"""
SAHA_DATA_DIR = __import__("os").environ.get("SAHA_DATA_DIR", "data")  # see paths.md
from pathlib import Path
import pandas as pd

ML = Path(f"{SAHA_DATA_DIR}")
DA = ML / "saha-data-access"
AN = ML / "analysis"
OUT = Path(__file__).with_name("release_manifest")

# ---------------- v1 breadth tier
m = pd.read_csv(DA / "zenodo/measurements.csv")
s1 = pd.read_parquet(DA / "data/samples.parquet")
dn = pd.read_parquet(DA / "data/donors.parquet")
he = pd.read_csv(DA / "zenodo/he_status.csv").set_index("sample_id").status
v1 = (m.merge(dn[["donor_core", "donor_id"]], on="donor_core", how="left")
       .merge(s1[["sample_id", "n_cells"]], on="sample_id", how="left"))
v1 = v1.assign(tier="v1 breadth", release="v1", release_status="open (Zenodo; AWS pending)", unit_type="donor core",
               unit_id=v1.donor_core, cells_in_unit=v1.cells, acquisition_cells=v1.n_cells,
               he_registration=v1.sample_id.map(he).fillna("not recorded"))

# analysis membership (machine-readable lists only; others marked as not yet linked)
plat = pd.read_csv(AN / "D_platform/source_data/saha/1_measurements.csv")
v1["in_fig2_platform_healthy"] = (v1.sample_id + "|" + v1.donor_core).isin(plat.sample_id + "|" + plat.donor_core)
c2 = v1.cohort.eq("NU_Dulai_IBD") & v1.panel_name.isin(["UCC 1K", "CosMx 1K", "Multi-tissue (377-plex)", "Xenium 377 MT"])
ibd = pd.read_csv(AN / "B_ibd/ibd_biology/axis_block_values.csv")
blocks = {f"{u.split('_')[0]}_{'ITDF00A' if t == 'Ileum' else 'RSDF00A'}" for u, t in zip(ibd.unit, ibd.tissue)}
v1["in_fig6_ibd_16_blocks"] = c2 & v1.donor_core.isin(blocks)
conch = pd.read_csv(AN / "G_conch/mapping_qc.csv")
v1["in_fig4_conch"] = v1.sample_id.isin(conch.store)

# ---------------- depth tier (v2)
s2 = pd.read_parquet(DA / "data/v2/samples.parquet")
d2 = pd.read_parquet(DA / "data/v2/donors.parquet")
cores = d2.groupby("slide_id").donor_core.nunique()
cmp_ = pd.read_csv(AN / "E_pros_depth/results/a2/per_core_cosmx_vs_xenium.csv").slide.value_counts()
v2 = s2.assign(tier="depth", release="v2-preview", release_status="reviewers now; open at publication", unit_type="TMA slide",
               unit_id=s2.slide_id, cells_in_unit=s2.n_cells, acquisition_cells=s2.n_cells,
               he_registration="same-section H&E registered (CosMx); serial for Xenium",
               organ="prostate", cohort="SAHA depth tier",
               notes=[f"{cores.get(sl, 0)} cores; {cmp_.get(sl.replace('PROS_', ''), 0)} compared CosMx vs Xenium"
                      for sl in s2.slide_id])

# ---------------- PBMC STAMP
sp = pd.read_csv(AN / "F_pbmc/tables/cosmx_spot_qc.csv")
ref = pd.read_csv(AN / "F_pbmc/tables/healthy_reference_samples.csv")
pb = pd.DataFrame(dict(tier="PBMC", release="pbmc-stamp", release_status="controlled until publication; open at publication", platform="cosmx", assay_type="rna",
                       panel_name="CosMx WTx (19K)", organ="PBMC", condition="normal", cohort="SAHA PBMC STAMP",
                       sample_id="PBMC_STAMP_flowcell_" + sp.spot.str[0], unit_type="spot", unit_id=sp.spot,
                       donor_id="PBMC " + sp.donor, cells_in_unit=sp.n_cells, he_registration="n.a."))
pb["acquisition_cells"] = pb.groupby("sample_id").cells_in_unit.transform("sum")
pb["in_pbmc_reference_20"] = pb.unit_id.isin(ref.spot)

cols = ["release", "tier", "release_status", "sample_id", "platform", "assay_type", "panel_name", "organ", "condition", "cohort",
        "slide_id", "run_id", "unit_type", "unit_id", "donor_id", "donor_patient", "cells_in_unit", "acquisition_cells",
        "he_registration", "in_fig2_platform_healthy", "in_fig6_ibd_16_blocks", "in_fig4_conch", "in_pbmc_reference_20",
        "notes"]
M = pd.concat([v1, v2, pb], ignore_index=True).reindex(columns=cols)
OUT.mkdir(exist_ok=True)
M.to_csv(OUT / "release_manifest.csv", index=False)

# ---------------- headline accounting (asserted)
acq = {"v1": s1.sample_id.nunique(), "depth": s2.sample_id.nunique(), "pbmc": pb.sample_id.nunique()}
cells = {"v1": int(s1.n_cells.sum()), "depth": int(s2.n_cells.sum()), "pbmc": int(sp.n_cells.sum())}
pat = {"v1": dn[dn.in_release].donor_id.nunique(), "depth": 7, "pbmc": sp.donor.nunique()}  # depth: 3 on A2 + 4 on A3 (lead's TMA case list)
v1_cores = dn[dn.in_release].donor_core.nunique()
dual = dn[dn.in_release].groupby("donor_id").organ.nunique().gt(1).sum()
unassigned = int(s1.n_cells.sum() - m.cells.sum())
ref_cells = int(sp[sp.spot.isin(ref.spot)].n_cells.sum())
T = dict(acq=sum(acq.values()), cells=sum(cells.values()), donors=sum(pat.values()))
assert (acq["v1"], cells["v1"], pat["v1"], v1_cores, len(m)) == (126, 12_408_790, 86, 115, 330)
assert T == dict(acq=135, cells=17_312_565, donors=102), T
assert len(sp) == 36 and len(ref) == 20 and cmp_.sum() == 68 and cores.sum() == 69
gallery_objects, gallery_cells = 126 + 4, cells["v1"] + cells["depth"]
assert gallery_cells == 14_092_170

md = f"""# SAHA release accounting (generated {pd.Timestamp.today():%Y-%m-%d} by build_release_manifest.py)

## Headline totals (manuscript)
| tier | acquisitions | cells | patients/donors | biological units | release |
|---|---:|---:|---:|---|---|
| v1 (breadth) | {acq['v1']} | {cells['v1']:,} | {pat['v1']} | {v1_cores} donor cores; {len(m)} core x acquisition measurements | open |
| v2-preview (prostate depth) | {acq['depth']} | {cells['depth']:,} | {pat['depth']} | {cores.sum()} cores on 2 TMAs ({cmp_.sum()} compared across platforms) | reviewers now; open at publication |
| pbmc-stamp | {acq['pbmc']} flow cells | {cells['pbmc']:,} | {pat['pbmc']} | {len(sp)} spots ({len(ref)} spots, {ref_cells:,} cells in the analyzed reference) | open at publication |
| **total** | **{T['acq']}** | **{T['cells']:,}** | **{T['donors']}** | | |

## Unit definitions
- Acquisition: one platform run of one slide/section (one released object, except that each depth-tier CosMx RNA + protein pair is released as one merged object).
- Measurement: acquisition x biological unit (donor core, TMA slide or PBMC spot). Cells are summed over measurements, never over overlapping donor groups.
- Patient/donor: one SAHA donor id per patient. {dual} v1 patients contribute two organs (cohort 2 ileum + rectum), so per-organ donor counts sum to more than {pat['v1']}.
- {unassigned:,} v1 cells sit outside any donor core (between TMA cores) and are in acquisition totals but in no measurement row.

## Reconciliation with public surfaces
| surface | states | relation to manuscript | action |
|---|---|---|---|
| Gallery (`docs/gallery`) | {gallery_objects} objects, {gallery_cells:,} cells | v1 (126) + depth tier (4 merged objects); excludes PBMC STAMP | note added 2026-11-20 (excludes pbmc-stamp; totals for all three releases) |
| Homepage stats | 17.3M cells, 102 donors (updated 2026-11-20; was 15.9M / 150, where 150 was the old Table 1 row count) | matches | none |
| Data-access repo (pushed) | 88 patients (3 CRC slides counted as 3 patients) | working tree has 86 (one CRC patient), uncommitted | commit/push the held 86 change |
| Homepage v1 line | 126 acquisitions, 12.4M cells | matches | none |

## Assumptions and limits
- Confirmed (lead, 2026-11-20): the 7 depth-tier patients are distinct from v1 prostate donors.
- Confirmed (lead, 2026-11-20): depth-tier A3 analysis core numbering (gc01-gc38) equals the release ids PROS_A3_geo1-38; core 33 (< 200 cells on a platform) is the one not compared.
- Analysis-membership flags exist only where a machine-readable list exists (Fig 2 healthy platform cores, Fig 4 CONCH slides, Fig 6 cohort 2 blocks, PBMC reference spots). Fig 3 (RNA-protein) and Fig 5 (follicles) membership is not yet linked.
- Per-object label provenance is in each object's obs['cell_type_broad_source'], not summarised here (see the release objects).
"""
(OUT / "release_accounting.md").write_text(md)
print(md)
print(M.groupby("tier").agg(rows=("unit_id", "size"), acquisitions=("sample_id", "nunique")))
print("flags:", {c: int(M[c].eq(True).sum()) for c in cols if c.startswith("in_")})

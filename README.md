# saha-2026-pub: code for the SAHA resource manuscript (v2)

Analysis and figure code for the SAHA (Spatial Atlas of Human Anatomy) resource manuscript (v2). The code for the earlier preprint is tagged `v1-preprint`. SAHA is a multi-platform,
multimodal spatial resource of 102 donors, 135 acquisitions and 17.3 M cells (CosMx and Xenium RNA, CosMx protein
and H&E on shared tissue blocks). The repository holds code only: no data, objects or images.
It is organised by figure; each figure folder holds the analyses whose outputs the figure draws.

## Layout

| Folder | Contents |
|---|---|
| `fig1_overview/` | Release counts and the atlas integration (from the v1 preprint, per-organ UMAPs) |
| `fig2_platform/` | Cross-platform calibration on shared blocks; whole-transcriptome prostate CosMx vs Xenium; 1K subset of WTx |
| `fig3_rna_protein/` | RNA–protein label agreement (MaxFuse matches) and depth controls |
| `fig4_he_morphology/` | CONCH tile morphotypes vs RNA lineage composition |
| `fig5_isotype/` | Plasma-cell isotype across gut and lymph node; GC regions (v1 preprint code in `v1_gc_isotype/`) |
| `fig6_ibd/` | Crohn's disease cohort, independent IBD cohort and healthy reference; cross-platform spatial replication |
| `fig7_benchmark/` | Pointer to `benchmark/` |
| `benchmark/` | Same-section prostate benchmark (1K → WTx, RNA → protein, H&E → cell type / expression) |
| `supplementary/` | Analyses that only feed supplementary figures (QC, 1K in-silico check, depth-confound sweep) |
| `tables/` | Builders for Tables S1–S6 and the candidate-label add-on (Table S3) |
| `figure_assembly/` | Panel and page assembly for Figures 1–7 and S1–S11 (`build_figures.py`; modules import each other, so they stay together) |
| `v1_legacy/` | v1 preprint code not used by any v2 figure |

Paths: every script reads `$SAHA_DATA_DIR`; the expected layout is in [`paths.md`](paths.md).
Folder names under `$SAHA_DATA_DIR/analysis/` (e.g. `I_depth_benchmark`, `E_pros_depth`) are the names the analyses
were run under; scripts write their outputs there and later steps read them.

## Figure / table → code

Release objects: v1 = ten-organ atlas SpatialData objects (`saha-v1-<organ>/*.zarr`); v2 = whole-transcriptome
prostate sections `SAHA_CosMx_PROS_A2.zarr`, `SAHA_CosMx_PROS_A3.zarr` (RNA + 64-plex protein + same-section H&E) and
`SAHA_XR_PROS_A2.zarr`, `SAHA_XR_PROS_A3.zarr` (Xenium 5K). Release tables: `saha-data-access`
(`data/donors.parquet`, `zenodo/measurements.csv`). Objects are available to reviewers now and will be openly released through the AWS Open Data Program and Zenodo at publication.
Figure pages are assembled by `figure_assembly/build_figures.py` from the modules named below.

| Figure / panels | Analysis code | Input objects | Output |
|---|---|---|---|
| Fig 1A–C, S1A–C | `fig1_overview/release_counts/` (`t01_per_organ.py`, `t2_donor_count.py`, `t13_upset_cores.py`, `run_release_rebuild.py`) | release tables, v1 objects | counts per organ / donor, UpSet of modalities; `fig1_v3.py`, `supp1_v3.py` |
| Fig 1D | `fig2_platform/prostate_wtx/` (`02_cosmx_vs_xenium.py`, `05_figures_tables.py`) | v2 CosMx + Xenium prostate | depth-tier summary table; `fig1_v3.py` |
| Fig 1E, S3 | `fig1_overview/atlas_integration/` | v1 objects | per-organ UMAPs and clusters; `fig1_v3.py`, `supp1_v3.py` |
| Fig 2A–B, S4 | `fig2_platform/calibration/` (`01_extract.py`, `02_analyze.py`, `08_identity_patient.py`), `variance_centered/`, `native_labels/`, `frozen_calibration/`, `shared_gene_hist/` | v1 CosMx 1K + Xenium 377 shared blocks; independent IBD cohort | per-gene offsets, centred profiles, variance components; `fig2_v3.py`, `supp2_v3.py`; Table S4 |
| Fig 2C–D | `fig2_platform/prostate_wtx/02_cosmx_vs_xenium.py`, `02c_core_contrast.py`, `label_free/` | v2 CosMx WTx + Xenium 5K | core-by-core ρ matrices; `fig2_v3.py` |
| Fig 2E–F, S5A–C | `fig2_platform/prostate_wtx/01_insilico_1k.py`, `01b_cluster_markers.py`, `01c_reference_types.py`; `supplementary/s5_insilico_1k/` | v2 CosMx WTx | 1K-subset ARI / F1; `fig3_v3.py`, `supp3_v3.py` |
| Fig 3A–B | external: `saha-scimap` (protein gating), `saha-maxfuse` (matching) | v1 CosMx protein + RNA | protein labels, MaxFuse matches |
| Fig 3C–F, S6, Table S5 | `fig3_rna_protein/maxfuse_metrics/`, `fig3_rna_protein/depth_confounds/` (`a1_thin_maxfuse.py`, `07_fig3f.py`), `fig2_platform/prostate_wtx/03_rna_protein.py` | MaxFuse outputs, v1 atlas AnnData, v2 prostate RNA + protein | κ per organ, per-marker ρ, thinning; `fig3_v3.py`, `fig4_v3.py`, `supp3_v3.py` |
| Fig 4, S7 | `fig4_he_morphology/` (+ `confounds/b_he_confounds.py`); tiling and CONCH embedding: external `LazySlide` | v1 H&E + CosMx RNA (7 GI slides) | per-FOV morphotype–lineage ρ, displacement curve, CCA; `fig5_v3.py`, `supp5_v3.py` |
| Fig 5, S8 | `fig5_isotype/isotype/` (`01_gc_composition_isotype.py`, `03_egress_isotype_stats.py`, `01_isotype_age.py`, `cluster/`), `fig5_isotype/v1_gc_isotype/` | v1 RNA objects (APE, ILE, COL, LN) | isotype per donor, GC composition, UTAG niches; `fig6_v3.py`, `supp5_v3.py` |
| Fig 6, S9 | `fig6_ibd/ibd/` (`scripts/`, `ibd_biology/`, `integration_3way/`, `disease_replication/`, `block_score/`, robustness checks), `fig6_ibd/spatial_replicability/`, `fig6_ibd/v1_upstream/` (cohort integration), `fig2_platform/calibration/03_label_transfer.py` | Crohn's disease cohort (CosMx 6K), independent IBD cohort (Li et al., 2026), v1 healthy reference | 3-way integration, block-level epithelial score, co-localization / niche / Moran's I replication; `fig7_v3.py`, `fig7a_schematic_draft.py`, `supp6_v3.py` |
| Fig 7, S10 | `benchmark/` | v2 `SAHA_CosMx_PROS_A{2,3}.zarr` + same-section H&E | per-target metrics, noise ceilings, CIs; `benchmark/scripts/fig_benchmark_{main,supp}.py` |
| Fig S2 | `supplementary/s2_qc/`, `fig1_overview/release_counts/t12_rnascope.py` | v1 objects; RNAscope quantification | QC violins, RNAscope vs CosMx; `supp2_v3.py` |
| Fig S11 | none (portal screenshots) | — | `supp1_v3.py` |
| Table S1 | `tables/build_table_s1.py`, `fig1_overview/release_counts/s10b_release_contents/make_table.py` | release tables (sex / age group from the registered tier) | `TableS1.xlsx` |
| Tables S2–S6 | `tables/build_tables_s2_s5.py`, `tables/build_release_manifest.py` | release tables, analysis outputs above | `TableS2.xlsx`–`TableS6.xlsx`, release manifest |
| Table S3 candidate labels | `tables/candidate_labels/` | v1 LN, PANC, LIV, BM objects + Tabula Sapiens references | candidate-label add-on columns |
| Methods checks | `supplementary/depth_confound_sweep/`, `fig1_overview/release_counts/t03_*`–`t09_*` | v1 objects | depth / detection controls, shared-gene and median-count checks |

Not in this repository:
- PBMC STAMP (Figure 1A counts, Figure S1D, Figure S5D–E): the processing code is released together with the PBMC
  STAMP objects.
- Figure panels cropped from artwork (Figure 1A–C schematics, Figure 3B UMAP art, Figure 4A pipeline, Figure 5A–B and
  5I, Figure S8A–E) are reused from the earlier submission's figure files; `figure_assembly/` reads them from
  `$SAHA_DATA_DIR/nature_2026_upload/`. The analysis code for those panels is in `fig1_overview/atlas_integration/`
  and `fig5_isotype/v1_gc_isotype/`.

## Benchmark end to end (central metric: Task 1, 1K panel → WTx, per-cell r ≈ 0.11)

```bash
conda env create -f environment.yml && conda activate saha-2026-pub
export SAHA_DATA_DIR=/path/to/saha_data        # holds release_v2/export/SAHA_CosMx_PROS_A{2,3}.zarr (paths.md)

# 1. labels, core assignment and RNA-protein pairs for the prostate sections
cd fig2_platform/prostate_wtx
python 01_insilico_1k.py && python 01c_reference_types.py && python 02_cosmx_vs_xenium.py && python 03_rna_protein.py
# 2. benchmark cell table and expression matrices
cd ../../benchmark/scripts
python 01_build_cells.py && python 02_extract_expression.py
# 3. Task 1 and noise ceilings
python 06_task1_panel_to_wtx.py      # -> $SAHA_DATA_DIR/analysis/I_depth_benchmark/out/t1/{per_gene,summary}.csv
python 07_noise_ceiling.py
# 4. per-core statistics, CIs and the headline table
cd ../stats && python 01_t1_stats.py && python 06_bench_summary.py   # -> bench_headlines.csv
```

Expected: ridge on 50 components, per-cell r 0.11 [0.108–0.115] (median over 1,728 genes of the mean of the two
folds; 95% CI from a core bootstrap); kNN-30 0.04; core-level r 0.80. Task 2 (`04_task2_rna_to_protein.py`) and Task 3
(`03a`–`03c` H&E coordinates and embeddings, `05_task3_he.py`, `08_task3_controls.py`) follow the same pattern;
Task 3 needs the gated UNI2-h / CONCH weights. Several steps were run as SLURM jobs (`*.sbatch` next to each script;
memory and time there). Task definitions, splits and file formats: [`benchmark/README.md`](benchmark/README.md).

## Related repositories

- [`rendeirolab/LazySlide`](https://github.com/rendeirolab/LazySlide) — whole-slide H&E tiling and CONCH embedding (Figure 4).
- [`saha-project/saha-maxfuse`](https://github.com/saha-project/saha-maxfuse) — MaxFuse RNA–protein cell matching (Figure 3).
- [`saha-project/saha-scimap`](https://github.com/saha-project/saha-scimap) — protein gating and annotation (Figure 3A).
- [`saha-project/saha-data-access`](https://github.com/saha-project/saha-data-access) — data portal and programmatic access.

## Environment

`conda env create -f environment.yml` (Python 3.11; versions of the authors' main analysis environment). Scripts run
in other environments (cluster jobs for spatialdata I/O, H&E embedding, nuclear segmentation, scVI integration) are
listed at the top of `environment.yml`; their versions will be pinned at release. R packages are listed there too.
`fig6_ibd/v1_upstream/integration/environment.yml` is the environment of the IBD integration.

## Citation and licence

See `CITATION.cff`. MIT licence (`LICENSE`).

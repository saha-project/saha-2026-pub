# SAHA v2-preview — depth-tier benchmark

Prediction tasks on the prostate depth tier, where CosMx whole-transcriptome RNA (WTx), 64-plex protein and H&E were
measured on the same section (slides PROS_A2 and PROS_A3; 7 patients, 69 TMA cores). This folder holds the cell table,
splits, baseline results and code behind Figure 7 and Figure S10 of the SAHA resource manuscript (v2).
The RNA counts and protein intensities themselves are in the v2-preview SpatialData objects (`SAHA_CosMx_PROS_A{2,3}.zarr`).

## Tasks

| task | input → target | cells | baselines (results/) |
|---|---|---|---|
| T1 1K → WTx | WTx counts of the 964 CosMx 1K panel genes → 2,000 most variable non-panel genes of the training slide | 386,446 | kNN-30 on 50 SVD components; ridge on 50 components; ridge on all panel genes |
| T2 RNA → protein | WTx RNA → 62 protein markers (isotype controls and imaging channels excluded) of the position-matched protein cell (≤ 3 µm) | 284,059 | protein's own gene; cell-type mean (reference, uses test labels); ridge on 50 components; ridge on 2,000 genes |
| T3 H&E → cell type / expression | same-section H&E crop centred on the cell → 10 curated cell types; 200 most variable genes | 370,062 on tissue | UNI2-h (56 µm, 112 µm) and CONCH (112 µm) embeddings + logistic / ridge; majority class; random embedding; surroundings-only embedding (cells 40–80 µm away) |

**Splits** (`splits.json`): train on one slide, test on the other (A2→A3, A3→A2). The slides carry different patients,
so the folds are patient-disjoint. Report each fold.

**Metrics**: Pearson r per target over the cells of the test slide; for T1 also over core means, for T3 over
cell-type means; macro-F1 and balanced accuracy for cell type (cells labelled `Unresolved` excluded). Per-cell r is
bounded by counting noise: `results/noise_ceiling_per_gene.csv` gives, per gene and slide, the split-half ceiling
(binomial thinning, Spearman–Brown); report per-cell r as a fraction of it.

**Normalisation**: log1p(counts per 10,000) per cell; T1 inputs are renormalised on the panel genes only; T2 protein
targets are log1p(mean intensity), z-scored within slide.

## Files

- `cells.parquet` — one row per benchmark cell. `cell_id` (`<slide>_<rna_obs_cell>`); `rna_obs_cell` = `obs['cell']`
  of table `rna` in `SAHA_CosMx_PROS_<slide>.zarr`; `protein_obs_cell` = `obs['cell']` of table `protein` for the
  matched protein cell (empty if none within 3 µm) and `protein_match_dist_um`; `donor_core` = release core ID;
  `x_um`, `y_um` = CosMx global coordinates; `cell_type` (10) and `cell_state` (23) = curated labels (Figure 2E of the
  manuscript); `he_x_px`, `he_y_px` = cell centre in level-0 pixels of the same-section H&E (0.2476 µm/px) after per-FOV
  refinement; `on_tissue` = the cell centre lies on H&E tissue (cells whose tissue was lost before staining are False).
- H&E embeddings are not included. `scripts/03c_embed.py` regenerates them (UNI2-h at 56 and 112 µm, CONCH at 112 µm)
  from the same-section H&E in the SpatialData objects and `he_x_px`/`he_y_px`; obtain the model weights from their authors.
- `results/` — per-target metrics for every baseline and fold, and the noise ceilings.
- `scripts/` — the pipeline (in this repo: `benchmark/scripts/`; uncertainty and aggregation in `benchmark/stats/`, nuclear-morphology baseline in `benchmark/nuclear_baseline/`) (01 cell table → 02 expression → 03 H&E coordinates and embeddings → 04–08 tasks →
  09 predictions → 11 staging) and figure scripts. Paths are relative to `$SAHA_DATA_DIR` (see `../paths.md`).
- `MANIFEST.tsv` — sha256 and size of every data file (cell table, splits, results).

## Notes

- UNI2-h (MahmoodLab/UNI2-h) and CONCH (MahmoodLab/CONCH) are gated models with their own terms of use, so their
  embeddings are not redistributed here.
- Access is by invitation until publication, as for the rest of v2-preview.
- *DUX4* tracks cell size (as does *RPS26*): it is far above negative-probe background (1.76 / 1.13
  counts per cell on A2 / A3, ~80× the negative probes) but is the target most correlated with log total transcripts
  (ρ = 0.35; RPS26 0.36; median target 0.10) and cell area (ρ = 0.28; median 0.08), consistent with nonspecific, size-scaling
  probe signal (D4Z4 repeat). It appears first in `t1/per_gene.csv` only because rows are sorted by training-slide
  variance. Across targets, per-gene predictability tracks how strongly a gene follows total counts (Spearman ρ = 0.85,
  ridge), so treat gains on such genes with care.
- T3 nuclear-morphology baseline (not in the manuscript): nuclear features (Cellpose 3 nuclei, 18 shape/stain features) reach
  macro-F1 0.16 [0.14, 0.17] and expression r 0.14 [0.13, 0.16]; position + area 0.13 / 0.14; H&E crop 0.29 / 0.18.

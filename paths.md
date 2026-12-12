# Data paths

Every script reads and writes under one root, set by the environment variable `SAHA_DATA_DIR`
(default `./data` if unset). Python scripts read it with one line at the top
(`SAHA_DATA_DIR = os.environ.get("SAHA_DATA_DIR", "data")`), R scripts with `Sys.getenv("SAHA_DATA_DIR")`,
and job scripts with `$SAHA_DATA_DIR`. Nothing else in the code is machine specific.

```bash
export SAHA_DATA_DIR=/path/to/saha_data
```

Layout under `$SAHA_DATA_DIR` that the scripts expect:

| Folder | Contents | Where it comes from |
|---|---|---|
| `release_v1/saha-v1-<organ>/` | Ten-organ atlas SpatialData objects (`*.zarr`), one per acquisition | SAHA release v1 (AWS Open Data and Zenodo at publication) |
| `release_v2/export/` | Whole-transcriptome prostate sections: `SAHA_CosMx_PROS_A2.zarr`, `SAHA_CosMx_PROS_A3.zarr` (RNA + protein tables) | SAHA release v2 |
| `release_v2/zarr/` | Xenium 5K prostate: `SAHA_XR_PROS_A2.zarr`, `SAHA_XR_PROS_A3.zarr` | SAHA release v2 |
| `release_v2/he/` | Same-section H&E of the prostate slides (`.svs`) | SAHA release v2 |
| `saha-data-access/` | Release tables (`data/donors.parquet`, `zenodo/measurements.csv`, `zenodo/he_status.csv`, `zenodo/release_breakdown.csv`); `private/` = registered access tier | [`saha-project/saha-data-access`](https://github.com/saha-project/saha-data-access) |
| `atlas_integration/` | Merged atlas AnnData (`SAHA_All_RNA.h5ad`, `SAHA_All_PRT.h5ad`, organ-wise objects) | `fig1_overview/atlas_integration/` from the v1 objects |
| `analysis/<X>/` | Intermediate outputs of each analysis (`out/`, `results/`, `tables/`); `<X>` is the analysis name the scripts were written under (e.g. `I_depth_benchmark`, `E_pros_depth`, `D_platform`, `B_ibd`) | written by the scripts in this repo |
| `manuscript/` | Figure panels and `tables/release_manifest/release_manifest.csv` | `figure_assembly/`, `tables/build_release_manifest.py` |
| `2025_SAHA/...` | v1 preprint intermediate objects (per-organ h5ad, IBD integration, UTAG niches) | `fig1_overview/atlas_integration/`, `fig5_isotype/v1_gc_isotype/`, `fig6_ibd/v1_upstream/` |

Job scripts (`*.sbatch`) were written for a SLURM cluster: submit them from their own folder
(`cd <folder> && sbatch job.sbatch`); they call the Python script next to them via `$SLURM_SUBMIT_DIR` and write logs
to `./logs/` (create it first). Partition names are those of the authors' cluster; change them for yours.

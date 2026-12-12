# Per-lineage (ct_major) pseudobulk over ALL panel genes for cohort 2 CosMx 6K / Xenium 5K (4 rectum blocks each),
# for the descriptive directional check in 07_screen.py. Read-only on sources. Output: pb_6k5k.csv.gz (long).
suppressMessages({library(Seurat); library(Matrix)})
SRC <- paste0(Sys.getenv("SAHA_DATA_DIR"), "/2025_SAHA/Analysis/IBD_integration/Dulai_IBD_data")
OUT <- paste0(Sys.getenv("SAHA_DATA_DIR"), "/analysis/B_ibd/ibd_biology/axis_screen")
res <- list()
for (d in c("CosMx_6k_4", "Xenium_5K_4")) for (f in list.files(file.path(SRC, d), pattern = "RDS$")) {
  id <- sub("_.*", "", f); so <- readRDS(file.path(SRC, d, f))
  cnt <- LayerData(so, assay = DefaultAssay(so), layer = "counts"); lab <- so@meta.data[colnames(cnt), "ct_major"]
  for (l in unique(lab)) {
    m <- cnt[, lab == l, drop = FALSE]
    res[[length(res) + 1]] <- data.frame(panel = d, sample_id = id, lineage = l, gene = rownames(m),
                                         sum = rowSums(m), ndet = rowSums(m > 0), ncell = ncol(m))
  }
  cat(d, id, "\n"); rm(so, cnt); gc()
}
write.csv(do.call(rbind, res), gzfile(file.path(OUT, "pb_6k5k.csv.gz")), row.names = FALSE)

# Export Dulai (C2) Seurat RDS -> per-sample meta CSV (+ counts MTX for CosMx 1K).
# Read-only on sources. Output: B_ibd/cache/dulai/<panel>/<id>_{meta.csv,counts.mtx,genes.txt}
suppressMessages({library(Seurat); library(Matrix)})
SRC <- paste0(Sys.getenv("SAHA_DATA_DIR"), "/2025_SAHA/Analysis/IBD_integration/Dulai_IBD_data")
OUT <- paste0(Sys.getenv("SAHA_DATA_DIR"), "/analysis/B_ibd/cache/dulai")
jobs <- list(c("CosMx_1k_16", "TRUE"), c("CosMx_6k_4", "FALSE"), c("Xenium_5K_4", "FALSE"))
for (j in jobs) {
  d <- j[1]; with_counts <- as.logical(j[2])
  dir.create(file.path(OUT, d), recursive = TRUE, showWarnings = FALSE)
  for (f in list.files(file.path(SRC, d), pattern = "RDS$")) {
    id <- sub("_.*", "", f)
    so <- readRDS(file.path(SRC, d, f))
    md <- so@meta.data
    crd <- GetTissueCoordinates(so[[Images(so)[1]]])
    rownames(crd) <- crd$cell
    md$x_raw <- crd[rownames(md), "x"]; md$y_raw <- crd[rownames(md), "y"]
    keep <- intersect(c("fov", "ct_major", "ct_minor", "x_raw", "y_raw", "nCount_Nanostring", "nCount_Xenium",
                        "x_centroid", "y_centroid", "CenterX_global_px", "CenterY_global_px"), colnames(md))
    out <- data.frame(cell = rownames(md), md[, keep, drop = FALSE])
    write.csv(out, file.path(OUT, d, paste0(id, "_meta.csv")), row.names = FALSE)
    if (with_counts) {
      cnt <- LayerData(so, assay = DefaultAssay(so), layer = "counts")
      writeMM(cnt, file.path(OUT, d, paste0(id, "_counts.mtx")))
      writeLines(rownames(cnt), file.path(OUT, d, paste0(id, "_genes.txt")))
      writeLines(colnames(cnt), file.path(OUT, d, paste0(id, "_cells.txt")))
    }
    cat(d, id, ncol(so), "cells\n")
    rm(so); gc()
  }
}

# Export cohort 2 Seurat RDS -> per-section meta CSV + counts MTX for the replicability analysis.
# Read-only on sources. Xenium 377 (16 sections), all genes. (CosMx 6K / Xenium 5K come from the IBD_Exploration h5ads instead.)
suppressMessages({library(Seurat); library(Matrix)})
SRC <- paste0(Sys.getenv("SAHA_DATA_DIR"), "/2025_SAHA/Analysis/IBD_integration/Dulai_IBD_data")
BASE <- paste0(Sys.getenv("SAHA_DATA_DIR"), "/analysis")
OUT <- file.path(BASE, "D_platform/spatial_replicability/cache")
shared <- read.csv(file.path(BASE, "D_platform/source_data/dulai/1_shared_genes_6K_5K.csv"))$gene
jobs <- list(c("Xenium_MT_16", "all"))
for (j in jobs) {
  d <- j[1]
  dir.create(file.path(OUT, d), recursive = TRUE, showWarnings = FALSE)
  for (f in list.files(file.path(SRC, d), pattern = "RDS$")) {
    id <- sub("_.*", "", f)
    if (file.exists(file.path(OUT, d, paste0(id, "_counts.mtx")))) next
    so <- readRDS(file.path(SRC, d, f))
    md <- so@meta.data
    crd <- GetTissueCoordinates(so[[Images(so)[1]]]); rownames(crd) <- crd$cell
    md$x_raw <- crd[rownames(md), "x"]; md$y_raw <- crd[rownames(md), "y"]
    keep <- intersect(c("fov", "ct_major", "ct_minor", "x_raw", "y_raw", "nCount_Nanostring", "nCount_Xenium",
                        "x_centroid", "y_centroid", "CenterX_global_px", "CenterY_global_px"), colnames(md))
    write.csv(data.frame(cell = rownames(md), md[, keep, drop = FALSE]), file.path(OUT, d, paste0(id, "_meta.csv")), row.names = FALSE)
    cnt <- LayerData(so, assay = DefaultAssay(so), layer = "counts")
    if (j[2] == "shared") cnt <- cnt[intersect(shared, rownames(cnt)), , drop = FALSE]
    writeMM(cnt, file.path(OUT, d, paste0(id, "_counts.mtx")))
    writeLines(rownames(cnt), file.path(OUT, d, paste0(id, "_genes.txt")))
    writeLines(colnames(cnt), file.path(OUT, d, paste0(id, "_cells.txt")))
    cat(d, id, ncol(so), "cells", nrow(cnt), "genes\n")
    rm(so, cnt); gc()
  }
}

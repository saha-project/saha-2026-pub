# Export cohort 2 CosMx 6K / Xenium 5K (4 rectum blocks each; full panels only exist as Seurat RDS) for ibd_biology.
# Per sample: (1) per-cell raw counts of Ig + epithelial candidate genes with nCount, ct_major, coordinates;
#             (2) epithelial pseudobulk over ALL panel genes (sum of raw counts, number of epithelial cells detecting).
# Read-only on sources. Output: cache_c2_6k5k/<panel>_<id>_{cells.csv.gz,epi_pb.csv}
suppressMessages({library(Seurat); library(Matrix)})
SRC <- paste0(Sys.getenv("SAHA_DATA_DIR"), "/2025_SAHA/Analysis/IBD_integration/Dulai_IBD_data")
OUT <- paste0(Sys.getenv("SAHA_DATA_DIR"), "/analysis/B_ibd/ibd_biology/cache_c2_6k5k")
PAT <- "^(IGH|IGK|IGL|JCHAIN|MZB1|XBP1|EPCAM)"
for (d in c("CosMx_6k_4", "Xenium_5K_4")) {
  for (f in list.files(file.path(SRC, d), pattern = "RDS$")) {
    id <- sub("_.*", "", f); so <- readRDS(file.path(SRC, d, f))
    cnt <- LayerData(so, assay = DefaultAssay(so), layer = "counts")
    md <- so@meta.data; crd <- GetTissueCoordinates(so[[Images(so)[1]]]); rownames(crd) <- crd$cell
    g <- grep(PAT, rownames(cnt), value = TRUE)
    out <- data.frame(cell = colnames(cnt), ct_major = md[colnames(cnt), "ct_major"],
                      x = crd[colnames(cnt), "x"], y = crd[colnames(cnt), "y"], nCount = colSums(cnt),
                      as.matrix(t(cnt[g, , drop = FALSE])), check.names = FALSE)
    write.csv(out, gzfile(file.path(OUT, paste0(d, "_", id, "_cells.csv.gz"))), row.names = FALSE)
    e <- cnt[, which(md[colnames(cnt), "ct_major"] == "Epithelial")]
    write.csv(data.frame(gene = rownames(e), sum = rowSums(e), ndet = rowSums(e > 0), ncell = ncol(e)),
              file.path(OUT, paste0(d, "_", id, "_epi_pb.csv")), row.names = FALSE)
    cat(d, id, ncol(cnt), "cells,", ncol(e), "epithelial; Ig-like genes:", paste(g, collapse = " "), "\n")
    rm(so, cnt, e); gc()
  }
}

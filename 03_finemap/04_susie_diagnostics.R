suppressPackageStartupMessages({
  library(susieR)
  library(data.table)
})

args <- commandArgs(trailingOnly = TRUE)
indir <- args[1]
cohort <- args[2]
if (length(args) < 2) {
  stop("usage: Rscript 04_susie_diagnostics.R <input-dir> <cohort>")
}
files <- sort(list.files(indir, pattern = "^HF[ML]*_L[0-9]+\\.tsv$"))
cat("loci:", length(files), "\n")
if (length(files) == 0) {
  stop("no fine-mapping inputs found in ", indir)
}

rows <- list()
for (f in files) {
  locus <- sub("\\.tsv$", "", f)
  out <- tryCatch({
    d <- fread(file.path(indir, f))
    n <- nrow(d)
    R <- matrix(readBin(sub("\\.tsv$", ".ld.bin", file.path(indir, f)),
                        "numeric", n * n, size = 4), n, n)
    z <- d$z
    kr <- suppressWarnings(kriging_rss(z, R, n = d$N[1]))
    cd <- kr$conditional_dist
    zsd <- cd$z_std_diff
    data.frame(locus_id = locus, n_variants = n,
               lambda = max(0, mean(zsd^2, na.rm = TRUE) - 1),
               median_abs_zstd = median(abs(zsd), na.rm = TRUE),
               frac_lr_pos = mean(cd$logLR > 0, na.rm = TRUE),
               max_lr = max(cd$logLR, na.rm = TRUE),
               cor_z_condz = cor(cd$z, cd$condmean),
               status = "ok")
  }, error = function(e) {
    data.frame(locus_id = locus, n_variants = NA, lambda = NA,
               median_abs_zstd = NA, frac_lr_pos = NA, max_lr = NA,
               cor_z_condz = NA, status = paste("error:", conditionMessage(e)))
  })
  rows[[locus]] <- out
  cat(sprintf("  %-10s lambda=%.4f  fracLR+=%.3f\n", locus,
              out$lambda[1], out$frac_lr_pos[1]))
}
res <- rbindlist(rows)
path <- file.path(dirname(indir), paste0("susie_ld_diagnostics_", cohort, ".tsv"))
fwrite(res, path, sep = "\t")
cat("wrote", path, "\n")
cat("lambda: min", min(res$lambda, na.rm = TRUE),
    " median", median(res$lambda, na.rm = TRUE),
    " max", max(res$lambda, na.rm = TRUE), "\n")

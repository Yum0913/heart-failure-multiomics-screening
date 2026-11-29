
suppressPackageStartupMessages({
  library(susieR)
  library(data.table)
})

args <- commandArgs(trailingOnly = TRUE)
indir <- args[1]
outdir <- args[2]
if (length(args) < 2) {
  stop("usage: Rscript 03_susie_run.R <input-dir> <output-dir>")
}
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)

files <- list.files(indir, pattern = "^HF[ML]*_L[0-9]+\\.tsv$", full.names = FALSE)
files <- sort(files)
cat("loci to fine-map:", length(files), "\n")
if (length(files) == 0) {
  stop("no fine-mapping inputs found in ", indir)
}

all_pip <- list()
all_cs <- list()
diag_rows <- list()

for (f in files) {
  lid <- sub("\\.tsv$", "", f)
  dat <- fread(file.path(indir, f))
  p <- nrow(dat)
  ld_path <- file.path(indir, paste0(lid, ".ld.bin"))
  if (!file.exists(ld_path)) {
    stop("LD matrix is missing: ", ld_path)
  }
  con <- file(ld_path, "rb")
  R <- matrix(readBin(con, "numeric", n = p * p, size = 4), nrow = p, ncol = p)
  close(con)
  R <- (R + t(R)) / 2
  dimnames(R) <- list(dat$SNP, dat$SNP)
  z <- dat$z
  names(z) <- dat$SNP
  n <- max(dat$N)
  t0 <- Sys.time()
  res <- tryCatch(
    susie_rss(z = z, R = R, n = n, L = 10,
              estimate_residual_variance = TRUE,
              z_ld_weight = 0.001,
              check_prior = FALSE, max_iter = 1000),
    error = function(e) { cat("  ", lid, "ERROR:", conditionMessage(e), "\n"); NULL })
  if (is.null(res)) {
    diag_rows[[lid]] <- data.table(locus_id = lid, status = "failed",
                                   n_variants = length(z), n_cs = NA_integer_,
                                   seconds = NA_real_)
    next
  }
  pip <- data.table(locus_id = lid, SNP = dat$SNP, pos = dat$pos,
                    pip = res$pip)
  all_pip[[lid]] <- pip

  cs <- susie_get_cs(res, Xcorr = R, coverage = 0.95, min_abs_corr = 0.0)
  if (!is.null(cs$cs) && length(cs$cs) > 0) {
      for (i in seq_along(cs$cs)) {
      el <- cs$cs[[i]]
      snps <- if (!is.null(names(el))) names(el) else
        if (is.character(el)) el else rownames(R)[el]
      pur <- tryCatch({
        if (!is.null(cs$purity) && nrow(cs$purity) >= i &&
            "min.abs.corr" %in% colnames(cs$purity))
          cs$purity[i, "min.abs.corr"] else NA_real_
      }, error = function(e) NA_real_)
      all_cs[[length(all_cs) + 1]] <- data.table(
        locus_id = lid, cs_id = paste0(lid, "_CS", i),
        SNP = snps,
        pos = dat$pos[match(snps, dat$SNP)],
        pip = res$pip[match(snps, dat$SNP)],
        cs_size = length(snps),
        cs_purity = pur,
        cs_pip_sum = sum(res$pip[match(snps, dat$SNP)]))
    }
  }
  diag_rows[[lid]] <- data.table(
    locus_id = lid, status = "ok", n_variants = length(z),
    n_cs = if (is.null(cs$cs)) 0L else length(cs$cs),
    seconds = as.numeric(difftime(Sys.time(), t0, units = "secs")),
    niter = res$niter, converged = res$converged)
  cat("  ", lid, ": p =", length(z), " CS =", diag_rows[[lid]]$n_cs, "\n")
}

pip_dt <- rbindlist(all_pip, fill = TRUE)
cs_dt <- if (length(all_cs)) rbindlist(all_cs, fill = TRUE) else
  data.table(locus_id = character(), cs_id = character(), SNP = character(),
             pos = integer(), pip = numeric(), cs_size = integer(),
             cs_purity = numeric(), cs_pip_sum = numeric())
diag_dt <- rbindlist(diag_rows, fill = TRUE)

fwrite(pip_dt, file.path(outdir, "susie_pip.tsv.gz"), sep = "\t")
fwrite(cs_dt, file.path(outdir, "susie_cs.tsv.gz"), sep = "\t")
fwrite(diag_dt, file.path(outdir, "susie_diagnostics.tsv"), sep = "\t")
cat("credible sets:", nrow(cs_dt), " variants:", nrow(pip_dt), "\n")

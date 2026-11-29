
suppressPackageStartupMessages({
  library(coloc)
  library(data.table)
})

args <- commandArgs(trailingOnly = TRUE)
indir <- args[1]
manifest_path <- args[2]
out_path <- args[3]
if (length(args) < 3) {
  stop("usage: Rscript 02_coloc_run.R <input-dir> <manifest> <output>")
}

man <- fread(manifest_path)
cat("pairs:", nrow(man), "\n")
if (nrow(man) == 0) {
  stop("colocalisation manifest has no pairs: ", manifest_path)
}
res <- vector("list", nrow(man))

for (i in seq_len(nrow(man))) {
  row <- man[i]
  res_abf <- NULL
  d <- fread(row$file)
  d <- d[is.finite(beta1) & is.finite(se1) & is.finite(beta2) & is.finite(se2) &
         se1 > 0 & se2 > 0]
  if (nrow(d) < 30) {
    res[[i]] <- data.table(pair_id = row$pair_id, status = "too_few_snps",
                           nsnps = nrow(d))
    next
  }
  maf1 <- pmin(pmax(d$maf_q, 1e-4), 0.5)
  d1 <- list(beta = d$beta1, varbeta = d$se1^2, snp = d$snp,
             position = d$`_pos`, type = "cc", MAF = maf1)
  d2 <- list(beta = d$beta2, varbeta = d$se2^2, snp = d$snp,
             position = d$`_pos`, N = max(d$n, 100), type = "quant", MAF = maf1)
  out <- tryCatch(
    suppressMessages(coloc.abf(d1, d2, p1 = 1e-4, p2 = 1e-4, p12 = 1e-5)),
    error = function(e) NULL)
  if (is.null(out)) {
    res[[i]] <- data.table(pair_id = row$pair_id, status = "coloc_error",
                           nsnps = nrow(d))
    next
  }
  s <- out$summary
  top <- out$results[which.max(out$results$SNP.PP.H4), ]
  res[[i]] <- data.table(
    pair_id = row$pair_id, locus_id = row$locus_id, kind = row$kind,
    tissue = row$tissue, feature = row$feature, index_rsid = row$index_rsid,
    status = "ok", nsnps = nrow(d),
    PP.H0 = s[["PP.H0.abf"]], PP.H1 = s[["PP.H1.abf"]],
    PP.H2 = s[["PP.H2.abf"]], PP.H3 = s[["PP.H3.abf"]],
    PP.H4 = s[["PP.H4.abf"]],
    top_snp = top$snp, top_snp_PP.H4 = top$SNP.PP.H4,
    beta1 = d$beta1[which(d$snp == top$snp)][1],
    beta2 = d$beta2[which(d$snp == top$snp)][1])
}

out <- rbindlist(res, fill = TRUE)
fwrite(out, out_path, sep = "\t")
cat("wrote", out_path, "rows:", nrow(out), "\n")
cat("PP.H4 >= 0.8:", sum(out$PP.H4 >= 0.8, na.rm = TRUE), "\n")
cat("PP.H3 >= 0.8 (independent signals):", sum(out$PP.H3 >= 0.8, na.rm = TRUE), "\n")

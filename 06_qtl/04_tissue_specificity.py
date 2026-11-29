from __future__ import annotations

import gzip
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "common"))

import hf_config as C
import hf_io as IO

EQTLGEN = C.EQTLGEN


def load_eqtlgen_genes(genes: set[str]) -> pd.DataFrame:
    if not os.path.exists(EQTLGEN):
        raise FileNotFoundError(EQTLGEN)
    rows = []
    with gzip.open(EQTLGEN, "rt", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        idx = {c: i for i, c in enumerate(header)}
        gene_col = idx.get("GeneSymbol", idx.get("gene", 1))
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) <= gene_col or f[gene_col] not in genes:
                continue
            rows.append(f)
    return pd.DataFrame(rows, columns=header)


def locus_windows(man: pd.DataFrame) -> dict[str, tuple[str, int, int]]:
    windows = {}
    for _, row in man.iterrows():
        d = pd.read_csv(row["file"], sep="\t", usecols=["BP19"])
        bp = pd.to_numeric(d["BP19"], errors="coerce").dropna()
        if len(bp):
            windows[row["pair_id"]] = (
                str(row["CHR"]), int(bp.min()), int(bp.max()))
    return windows


def main() -> int:
    cohort = sys.argv[1] if len(sys.argv) > 1 else "META_HERMES_FinnGen"
    man = IO.read_table(C.work("qtl", f"coloc_eqtl_manifest_{cohort}.tsv"))
    if man.empty:
        raise RuntimeError("The eQTL colocalisation manifest is empty")
    genes = IO.read_table(C.work("ref", "genes_GRCh38.tsv"))
    sym = dict(zip(genes["gene_id"], genes["symbol"]))
    man = man.assign(symbol=man["feature"].map(sym))
    wanted = set(man["symbol"].dropna().astype(str))
    print(f"looking up {len(wanted)} symbols in eQTLGen", flush=True)

    eg = load_eqtlgen_genes(wanted)
    if eg.empty:
        raise RuntimeError("No requested genes were found in eQTLGen")
    eg = eg.copy()
    eg["GeneSymbol"] = eg["GeneSymbol"].astype(str)
    eg["SNPChr"] = eg["SNPChr"].astype(str).str.replace(r"\.0$", "", regex=True)
    eg["SNPPos"] = pd.to_numeric(eg["SNPPos"], errors="coerce")
    eg["Pvalue"] = pd.to_numeric(eg["Pvalue"], errors="coerce")
    print(f"eQTLGen rows kept: {len(eg):,}", flush=True)

    windows = locus_windows(man)
    rows = []
    grouped = dict(tuple(eg.groupby("GeneSymbol", sort=False)))
    for _, m in man.iterrows():
        symbol = m["symbol"]
        sub = grouped.get(str(symbol), pd.DataFrame(columns=eg.columns))
        hit = sub
        chrom, lo, hi = windows.get(
            m["pair_id"], (str(m["CHR"]), -1, -1))
        if len(sub) and lo >= 0:
            hit = sub[
                sub["SNPChr"].eq(chrom)
                & sub["SNPPos"].between(lo, hi)
            ]
        min_any = (
            float(sub["Pvalue"].min())
            if len(sub) and sub["Pvalue"].notna().any() else np.nan)
        min_window = (
            float(hit["Pvalue"].min())
            if len(hit) and hit["Pvalue"].notna().any() else np.nan)
        rows.append({
            "pair_id": m["pair_id"],
            "locus_id": m["locus_id"],
            "gene": m["feature"],
            "symbol": symbol,
            "blood_n_snps_gene": int(len(sub)),
            "blood_min_p_gene": min_any,
            "blood_significant_any": bool(
                np.isfinite(min_any) and min_any < 5e-8),
            "window_chr": chrom,
            "window_start_grch37": lo,
            "window_end_grch37": hi,
            "blood_n_snps_window": int(len(hit)),
            "blood_min_p_window": min_window,
            "blood_significant_window": bool(
                np.isfinite(min_window) and min_window < 5e-8),
            "blood_evaluable_window": bool(len(hit) > 0),
        })

    out = pd.DataFrame(rows)
    out["blood_n_snps"] = out["blood_n_snps_window"]
    out["blood_min_p"] = out["blood_min_p_window"]
    out["blood_significant"] = out["blood_significant_window"]
    summary_path = C.work("qtl", "eqtlgen_locus_summary.tsv")
    IO.write_table(out, summary_path)
    sig = eg[eg["Pvalue"] < 5e-8]
    IO.write_table(sig, C.work("qtl", "eqtlgen_significant.tsv.gz"))

    print(
        f"locus-gene pairs: {len(out):,} | "
        f"evaluable in window: {int(out['blood_evaluable_window'].sum()):,} "
        f"| window-significant: "
        f"{int(out['blood_significant_window'].sum()):,}",
        flush=True,
    )
    print(
        f"gene-level evaluable: {int((out['blood_n_snps_gene'] > 0).sum()):,} "
        f"| any-significant: {int(out['blood_significant_any'].sum()):,}",
        flush=True,
    )

    coloc_path = C.work("qtl", f"coloc_eqtl_{cohort}.tsv")
    if os.path.exists(coloc_path):
        cp = IO.read_table(coloc_path)
        hit = cp[cp["PP.H4"] >= C.COLOC_PPH4]
        merged = hit.merge(
            out[["pair_id", "symbol", "blood_n_snps_gene",
                 "blood_min_p_gene", "blood_significant_any",
                 "blood_n_snps_window", "blood_min_p_window",
                 "blood_significant_window", "blood_evaluable_window"]],
            on="pair_id", how="left",
        )
        IO.write_table(
            merged, C.work("qtl", f"blood_control_{cohort}.tsv"))
        IO.write_table(
            merged, C.out(f"blood_control_{cohort}.tsv"))
        n = len(merged)
        k = int(merged["blood_significant_window"].fillna(False).sum())
        print(
            f"{cohort}: {k}/{n} heart-colocalising pairs also have a "
            f"genome-wide significant eQTLGen signal in the same "
            f"GRCh37 window",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    with IO.step_log("step05b_tissue_specificity"):
        raise SystemExit(main())

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "common"))

import hf_config as C
import hf_genes as GN
import hf_io as IO

COHORTS = {
    "GSE141910_HF": ("GSE141910_DE_HF_vs_NF.tsv.gz", "HF_vs_NF"),
    "GSE141910_DCM": ("GSE141910_DE_DCM_vs_NF.tsv.gz", "DCM vs NF"),
    "GSE116250_DCM": ("GSE116250_DE_DCM_vs_NF.tsv.gz", "DCM vs NF"),
    "GSE116250_ICM": ("GSE116250_DE_ICM_vs_NF.tsv.gz", "ICM vs NF"),
    "GSE145154_pseudobulk": ("GSE145154_pseudobulk_DE_HF_vs_NF.tsv.gz",
                             "HF vs NF"),
}

def main() -> int:
    cohort = sys.argv[1] if len(sys.argv) > 1 else "META_HERMES_FinnGen"
    att = C.out(f"locus_layer_attribution_{cohort}.tsv")
    if not os.path.exists(att):
        raise FileNotFoundError(
            "Missing locus-layer attribution table. Run "
            "08_mediation/01_layer_classification.py first: " + att
        )
    a = pd.read_csv(att, sep="\t")
    gt = GN.load()
    sym = dict(zip(gt["gene_id"], gt["symbol"]))
    a["symbol"] = a["gene"].map(sym)

    tables = {}
    for name, (fname, label) in COHORTS.items():
        p = C.work("bulk", fname)
        if os.path.exists(p):
            d = IO.read_table(p)
            if "gene" in d.columns:
                d = d.set_index("gene")
            tables[name] = d
            print(f"  loaded {name}: {len(d):,} genes")
    if not tables:
        raise FileNotFoundError(
            "No processed bulk-cohort DE tables were found. Run "
            "05_rna/02_bulk_validation.py first."
        )

    rows = []
    for _, r in a.iterrows():
        g = str(r["gene"])
        rec = {"locus_id": r["locus_id"], "gene": g,
               "symbol": sym.get(g, ""), "class": r["class"],
               "eQTL_beta": r.get("beta_RNA"),
               "MR_RNA_beta": r.get("MR_RNA_beta")}
        for name, d in tables.items():
            if g in d.index:
                rec[f"{name}_log2FC"] = float(d.loc[g, "log2FC"])
                rec[f"{name}_p"] = float(d.loc[g, "p"])
        rows.append(rec)
    out = pd.DataFrame(rows)
    IO.write_table(
        out, C.work("validation", "target_gene_bulk_concordance.tsv"))
    IO.write_table(
        out, C.out("S6_target_gene_bulk_concordance.tsv"))

    summary = []
    for name in tables:
        col = f"{name}_log2FC"
        if col not in out:
            continue

        from scipy import stats
        for ref, label in (("MR_RNA_beta", "MR direction"),
                           ("eQTL_beta", "eQTL effect-allele direction")):
            sub = out.dropna(subset=[col, ref])
            if sub.empty:
                continue
            agree = np.sign(sub[col]) == np.sign(sub[ref])
            k, n = int(agree.sum()), len(agree)
            p = float(stats.binomtest(k, n, 0.5, alternative="greater").pvalue)
            summary.append({"cohort": name, "reference": label,
                            "n_genes_matched": n, "n_same_direction": k,
                            "fraction_concordant": k / n,
                            "binomial_p": p})
            print(f"  {name} [{label}]: {k}/{n} ({k / n:.1%}, p={p:.3g})")
    summary_table = pd.DataFrame(summary)
    IO.write_table(
        summary_table, C.work("validation", "concordance_summary.tsv"))
    IO.write_table(
        summary_table, C.out("S6_concordance_summary.tsv"))
    print("wrote",
          C.work("validation", "concordance_summary.tsv"),
          "and",
          C.out("S6_concordance_summary.tsv"))
    return 0

if __name__ == "__main__":
    with IO.step_log("step10a_bulk_concordance"):
        raise SystemExit(main())

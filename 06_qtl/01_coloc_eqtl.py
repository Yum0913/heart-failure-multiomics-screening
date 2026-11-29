from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "common"))

import hf_config as C
import hf_io as IO
import hf_liftover as LV
import hf_qtl as Q

EQTL = C.EQTL_HEART
COHORT = sys.argv[1] if len(sys.argv) > 1 else "HERMES"
MIN_SNPS = 50
OUT = C.work("qtl", f"coloc_input_{COHORT}")

def main() -> int:
    IO.require(*(list(EQTL.values()) + [p + ".tbi" for p in EQTL.values()]))
    loci = IO.read_table(C.work("finemap", f"loci_{COHORT}.tsv"))
    gwas = IO.read_table(C.work("gwas", f"{COHORT}.qc.parquet"))
    chain = LV.load()
    os.makedirs(OUT, exist_ok=True)
    manifest = []

    for _, loc in loci.iterrows():
        chrom = str(loc["CHR"])
        start, end = int(loc["start"]), int(loc["end"])
        g = gwas[(gwas["CHR"].astype(str) == chrom)
                 & gwas["BP"].between(start, end)].copy()
        if len(g) < MIN_SNPS:
            continue

        g38 = []
        for _, r in g.iterrows():
            hit = chain.lift(chrom, int(r["BP"]) - 1)
            if hit and hit[0] == str(chrom):
                g38.append((int(hit[1]) + 1, int(r["BP"]), r["EA"], r["OA"],
                            r["BETA"], r["SE"], r["EAF"]))
        if len(g38) < MIN_SNPS:
            print(f"  {loc['locus_id']}: only {len(g38)} lifted variants - skip")
            continue
        gg = pd.DataFrame(g38, columns=["BP", "BP19", "EA", "OA", "BETA",
                                        "SE", "EAF"])
        gg["CHR"] = str(chrom)
        s38 = int(np.min(gg["BP"]) - 1)
        e38 = int(np.max(gg["BP"]) + 1)
        n_ok = 0
        for tissue, path in EQTL.items():
            if not os.path.exists(path):
                continue
            q = Q.read_eqtlcat(path, str(chrom), s38, e38)
            if q.empty:
                continue
            for gene, sub in q.groupby("feature"):
                h = Q.harmonise(gg, sub)
                if len(h) < MIN_SNPS:
                    continue
                tag = f"{loc['locus_id']}__{tissue}__{gene}"
                io_path = os.path.join(OUT, tag + ".tsv")
                h2 = h.assign(beta1=h["BETA"], se1=h["SE"])
                Q.write_coloc_input(h2, io_path)
                manifest.append({
                    "pair_id": tag, "locus_id": loc["locus_id"],
                    "tissue": tissue, "feature": gene, "kind": "eqtl",
                    "index_rsid": loc["index_rsid"], "CHR": chrom,
                    "n_snps": len(h),
                    "n_gwas_window": len(gg),
                    "n_qtl_window": int(q["feature"].eq(gene).sum()),
                    "file": io_path})
                n_ok += 1
        print(f"  {loc['locus_id']}: {n_ok} locus-gene-tissue coloc inputs")

    man = pd.DataFrame(manifest)
    IO.write_table(man, C.work("qtl", f"coloc_eqtl_manifest_{COHORT}.tsv"))
    print(f"total coloc inputs: {len(man)}")
    if man.empty:
        raise RuntimeError(
            "No eQTL colocalisation inputs were generated. Check the "
            "harmonised eQTL files and locus definitions."
        )
    if len(man):
        print(man["tissue"].value_counts().to_string())
        print("unique genes:", man["feature"].nunique())
    return 0

if __name__ == "__main__":
    with IO.step_log("step05_coloc_eqtl"):
        raise SystemExit(main())

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "common"))

import hf_config as C
import hf_io as IO
import hf_ld as LD

COHORT = sys.argv[1] if len(sys.argv) > 1 else "HERMES"
OUTDIR = C.work("finemap", f"susie_input_{COHORT}")

def nearest_pd(R: np.ndarray, eps: float = 1e-6) -> tuple[np.ndarray, float]:

    R = (R + R.T) / 2.0
    w, _ = np.linalg.eigh(R)
    shift = 0.0
    if w.min() < eps:
        shift = eps - w.min()
        R = R + np.eye(R.shape[0]) * shift
        d = np.sqrt(np.diag(R))
        R = R / np.outer(d, d)
    return R, float(shift)

def main() -> int:
    gwas = IO.read_table(C.work("gwas", f"{COHORT}.qc.parquet"))
    loci = IO.read_table(C.work("finemap", f"loci_{COHORT}.tsv"))
    os.makedirs(OUTDIR, exist_ok=True)
    reader = LD.PanelReader("EUR")
    meta = []
    for _, loc in loci.iterrows():
        chrom = str(loc["CHR"])
        start, end = int(loc["start"]), int(loc["end"])
        g = gwas[(gwas["CHR"].astype(str) == chrom)
                 & gwas["BP"].between(start, end)].copy()
        g["z"] = g["BETA"] / g["SE"]
        g = g[np.isfinite(g["z"])]
        merged, R, info = LD.match_region(chrom, start, end, g, reader=reader)
        if len(merged) < 5:
            print(f"  {loc['locus_id']}: only {len(merged)} matched variants "
                  f"(of {len(g)} in window) - skipped")
            continue
        kept = merged["rsid"].tolist()
        if R.shape[0] != len(kept):
            raise RuntimeError(
                f"LD matrix has {R.shape[0]} rows for {len(kept)} variants"
            )
        R, shift = nearest_pd(R)
        merged = merged.rename(columns={"rsid": "SNP", "BP": "pos",
                                        "EAF": "af", "MAF": "maf"})
        merged[["SNP", "pos", "EA", "OA", "af", "maf", "BETA", "SE", "z", "P",
                "N"]].to_csv(os.path.join(OUTDIR, f"{loc['locus_id']}.tsv"),
                             sep="\t", index=False)

        R.astype("<f4").tofile(os.path.join(OUTDIR, f"{loc['locus_id']}.ld.bin"))
        meta.append({"locus_id": loc["locus_id"], "index_rsid": loc["index_rsid"],
                     "CHR": chrom, "BP": int(loc["BP"]),
                     "start": start, "end": end, "n_variants": len(kept),
                     "n_gwas_in_window": int(len(g)),
                     "n_pd_correction": shift,
                     "min_eig_after": float(np.linalg.eigvalsh(R).min()),
                     "N": float(loc["N"]),
                     "index_p": float(loc["P"]),
                     "index_beta": float(loc["BETA"])})
        print(f"  {loc['locus_id']}: {len(kept)} variants in LD ("
              f"{len(g)} GWAS in window), pd_shift={shift:.2e}")
    if not meta:
        raise RuntimeError(
            "No locus had at least five variants with matched LD and genotype data."
        )
    IO.write_table(pd.DataFrame(meta), C.work("finemap", f"susie_meta_{COHORT}.tsv"))
    with open(os.path.join(OUTDIR, "_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(f"prepared {len(meta)} loci -> {OUTDIR}")
    return 0

if __name__ == "__main__":
    with IO.step_log("step02b_susie_prepare"):
        raise SystemExit(main())

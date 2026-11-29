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


TOP_N = 50


def interval_lookup(peaks: pd.DataFrame) -> dict:
    index = {}
    for chrom, sub in peaks.groupby("chrom"):
        starts = sub["start"].to_numpy(np.int64)
        ends = sub["end"].to_numpy(np.int64)
        order = np.argsort(starts)
        starts = starts[order]
        ends = ends[order]
        index[str(chrom)] = (starts, ends, np.maximum.accumulate(ends))
    return index


def overlaps(chrom: str, pos: int, index: dict) -> bool:
    entry = index.get(str(chrom))
    if entry is None or not np.isfinite(pos):
        return False
    starts, _, cumulative_ends = entry
    i = int(np.searchsorted(starts, pos, side="right")) - 1
    return i >= 0 and bool(cumulative_ends[i] >= pos)


def main() -> int:
    cohort = sys.argv[1] if len(sys.argv) > 1 else "META_HERMES_FinnGen"
    pip_path = C.work("finemap", f"susie_out_{cohort}", "susie_pip.tsv.gz")
    loci_path = C.work("finemap", f"loci_{cohort}.tsv")
    peak_path = C.work("atac", "ccre_all_peaks.tsv.gz")
    IO.require(pip_path, loci_path, peak_path)
    IO.require(C.REF["chain"])

    pip = IO.read_table(pip_path)
    loci = IO.read_table(loci_path)
    loci["CHR"] = loci["CHR"].astype(str)
    peaks = IO.read_table(peak_path)
    peaks = peaks[peaks["is_ccre"]].copy()
    peaks["chrom"] = peaks["chrom"].astype(str)
    peak_index = interval_lookup(peaks)
    chain = LV.load()

    top = (pip.sort_values(["locus_id", "pip"], ascending=[True, False])
              .groupby("locus_id", group_keys=False).head(TOP_N))
    chrom_by_locus = dict(zip(loci["locus_id"], loci["CHR"]))
    rows = []
    for locus, sub in top.groupby("locus_id"):
        chrom = chrom_by_locus[locus]
        for row in sub.itertuples():
            hit = chain.lift(chrom, int(row.pos) - 1)
            bp38 = int(hit[1]) + 1 if hit else np.nan
            rows.append({
                "locus_id": locus,
                "snp": row.SNP,
                "CHR": chrom,
                "BP19": int(row.pos),
                "BP38": bp38,
                "pip": float(row.pip),
                "in_cCRE": overlaps(chrom, bp38, peak_index),
            })

    out = pd.DataFrame(rows)
    IO.write_table(out, C.work("atac", "top_pip_variant_ccre_overlap.tsv"))
    print(f"top-PIP variants inspected: {len(out)}")
    print(f"top-PIP variants in a cell-type cCRE: {int(out['in_cCRE'].sum())}")
    print(f"fraction in a cell-type cCRE: {out['in_cCRE'].mean():.6f}")
    return 0


if __name__ == "__main__":
    with IO.step_log("step03b_variant_ccre_overlap"):
        raise SystemExit(main())

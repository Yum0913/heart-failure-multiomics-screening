from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "common"))

import hf_config as C
import hf_io as IO
import hf_ld as LD

def clump(chrom: str, sub: pd.DataFrame, reader: LD.PanelReader,
          r2_thresh: float = C.CLUMP_R2, kb: int = C.CLUMP_KB) -> list[dict]:

    sub = sub.sort_values("BP").reset_index(drop=True)
    win = kb * 1000

    groups, cur = [], [0]
    for i in range(1, len(sub)):
        if sub.loc[i, "BP"] - sub.loc[cur[-1], "BP"] <= win:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)

    picks = []
    for g in groups:
        block = sub.loc[g]
        lo, hi = int(block["BP"].min() - 1), int(block["BP"].max())
        matched, R, info = LD.match_region(chrom, lo, hi, block, reader=reader)
        if info["n_matched"] < 2:
            picks += [{"index_rsid": r["rsid"], "n_absorbed": 0, "r2max": np.nan}
                      for _, r in block.iterrows()]
            continue
        R2 = R ** 2
        bp = matched["BP"].to_numpy()
        pvals = matched["P"].to_numpy()
        n = len(matched)
        rank = np.argsort(pvals)
        taken = np.zeros(n, bool)
        for k in rank:
            if taken[k]:
                continue
            taken[k] = True
            near = np.abs(bp - bp[k]) <= win
            mate = (R2[k] > r2_thresh) & near
            n_abs = int((mate & ~taken).sum())
            taken |= mate
            others = near & (np.arange(n) != k)
            picks.append({"index_rsid": matched["rsid"].iloc[k],
                          "n_absorbed": n_abs,
                          "r2max": float(np.nanmax(R2[k][others]))
                          if others.any() else np.nan})
    return picks

def main() -> int:
    cohort = sys.argv[1] if len(sys.argv) > 1 else "HERMES"
    prefix = "HFM" if cohort != "HERMES" else "HF"
    df = IO.read_table(C.work("gwas", f"{cohort}.qc.parquet"))
    print(f"cohort={cohort}  index-prefix={prefix}")
    sig = df[df["P"] < C.GWAS_P].copy()
    df["CHR"] = df["CHR"].astype(str)
    sig["CHR"] = sig["CHR"].astype(str)
    print(f"genome-wide significant variants: {len(sig)}")
    reader = LD.PanelReader("EUR")
    rows = []
    for chrom, sub in sig.groupby("CHR"):
        if sub["rsid"].nunique() == 0:
            continue
        if not os.path.exists(LD.vcf_path(chrom)):
            raise FileNotFoundError(
                f"1000G panel is required for chromosome {chrom}: "
                + LD.vcf_path(chrom)
            )
        picks = clump(chrom, sub, reader)
        for p in picks:
            hit = sig[sig["rsid"] == p["index_rsid"]].iloc[0]
            rows.append({
                "locus_id": None, "index_rsid": p["index_rsid"],
                "CHR": chrom, "BP": int(hit["BP"]),
                "EA": hit["EA"], "OA": hit["OA"], "EAF": float(hit["EAF"]),
                "BETA": float(hit["BETA"]), "SE": float(hit["SE"]),
                "P": float(hit["P"]), "N": float(hit["N"]),
                "n_absorbed": p["n_absorbed"], "r2max_within": p["r2max"],
            })
    loci = pd.DataFrame(rows).sort_values(["CHR", "BP"]).reset_index(drop=True)
    loci["locus_id"] = [f"{prefix}_L{i + 1:03d}" for i in range(len(loci))]
    loci["start"] = (loci["BP"] - C.LOCUS_FLANK).clip(lower=1).astype(int)
    loci["end"] = (loci["BP"] + C.LOCUS_FLANK).astype(int)
    IO.write_table(loci, C.work("finemap", f"loci_{cohort}.tsv"))
    print(f"independent loci: {len(loci)}")
    print(loci[["locus_id", "index_rsid", "CHR", "BP", "P",
                "n_absorbed"]].to_string(index=False))
    return 0

if __name__ == "__main__":
    with IO.step_log("step02a_locus_selection"):
        raise SystemExit(main())

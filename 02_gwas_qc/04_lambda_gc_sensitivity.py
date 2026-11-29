from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "common"))
import hf_config as C
import hf_io as IO

CHI2_MEDIAN_NULL = 0.4549

def lambda_gc(p: np.ndarray) -> float:
    p = np.asarray(p, float)
    p = p[np.isfinite(p) & (p > 0)]
    chi2 = stats.chi2.isf(p, 1)
    return float(np.median(chi2) / CHI2_MEDIAN_NULL)

def main() -> int:
    cohort = sys.argv[1] if len(sys.argv) > 1 else "META_HERMES_FinnGen"
    out = {"cohort": cohort}
    for name in ("HERMES", "FinnGen", cohort):
        t = IO.read_table(C.work("gwas", f"{name}.qc.parquet"),
                          columns=["CHR", "BP", "P"])
        out[f"lambda_gc_{name}"] = lambda_gc(t["P"].to_numpy())
        out[f"n_variants_{name}"] = int(len(t))
        out[f"n_gws_{name}"] = int((t["P"] < 5e-8).sum())

    t = IO.read_table(C.work("gwas", f"{cohort}.qc.parquet"),
                      columns=["CHR", "BP", "P"])
    t["CHR"] = t["CHR"].astype(str)
    loci = IO.read_table(C.work("finemap", f"loci_{cohort}.tsv"))
    loci["CHR"] = loci["CHR"].astype(str)
    keep = np.ones(len(t), bool)
    for _, L in loci.iterrows():
        m = (t["CHR"] == L["CHR"]).to_numpy()
        keep &= ~(m & t["BP"].between(int(L["start"]), int(L["end"])).to_numpy())
    out["n_variants_loci_removed"] = int(keep.sum())
    out["lambda_gc_loci_removed"] = lambda_gc(t.loc[keep, "P"].to_numpy())
    out["lambda_gc_loci_kept"] = lambda_gc(t.loc[~keep, "P"].to_numpy())
    out["n_variants_loci_kept"] = int((~keep).sum())

    per_chr = {}
    for c, sub in t.groupby("CHR"):
        per_chr[str(c)] = {"n": int(len(sub)),
                           "lambda_gc": lambda_gc(sub["P"].to_numpy()),
                           "n_gws": int((sub["P"] < 5e-8).sum())}
    out["per_chromosome"] = per_chr

    path = C.out(f"lambda_gc_sensitivity_{cohort}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    for k, v in out.items():
        if k != "per_chromosome":
            print("%-34s %s" % (k, v))
    print("wrote", path)
    return 0

if __name__ == "__main__":
    with IO.step_log("step01d_lambda_gc"):
        raise SystemExit(main())

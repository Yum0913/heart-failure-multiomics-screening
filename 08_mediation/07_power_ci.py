from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "common"))
import hf_config as C
import hf_io as IO

STRATA = [("all", 0), ("z_own_min_ge_4", 4), ("z_own_min_ge_5", 5),
          ("z_own_min_ge_6", 6)]

def main() -> int:
    cohort = sys.argv[1] if len(sys.argv) > 1 else "META_HERMES_FinnGen"
    pg = IO.read_table(C.work("mediation",
                              f"layer_attribution_per_gene_{cohort}.tsv"))
    b = pg[pg["beta_same_variant"].astype(bool)].copy()
    b = b.drop_duplicates(subset=["locus_id", "gene"])
    pw = IO.read_table(C.work("mediation",
                              f"peak_power_conditioning_{cohort}.tsv"))
    b = b.merge(pw[["locus_id", "gene", "z_own_min"]],
                on=["locus_id", "gene"], how="left")
    b = b.dropna(subset=["peak_dist_kb"])
    rng = np.random.default_rng(C.SEED)
    rows = []
    for name, thr in STRATA:
        s = b if thr == 0 else b[b["z_own_min"] >= thr]
        v = s["peak_dist_kb"].to_numpy(float)
        if not len(v):
            continue
        bs = np.array([np.median(rng.choice(v, len(v), replace=True))
                       for _ in range(C.N_BOOT)])
        bf = np.array([(rng.choice(v, len(v), replace=True) > 50).mean()
                       for _ in range(C.N_BOOT)])
        rows.append({
            "stratum": name, "n": int(len(v)),
            "median_kb": float(np.median(v)),
            "median_kb_lo": float(np.quantile(bs, 0.025)),
            "median_kb_hi": float(np.quantile(bs, 0.975)),
            "fraction_gt50kb": float((v > 50).mean()),
            "fraction_gt50kb_lo": float(np.quantile(bf, 0.025)),
            "fraction_gt50kb_hi": float(np.quantile(bf, 0.975))})
    out = pd.DataFrame(rows)
    if out.empty:
        raise RuntimeError(
            "No peak-distance observations were available for bootstrap CIs."
        )
    path = C.out(f"peak_distance_ci_{cohort}.tsv")
    IO.write_table(out, path)
    print(out.to_string(index=False))
    print("wrote", path)
    return 0

if __name__ == "__main__":
    with IO.step_log("step08d_peak_distance_ci"):
        raise SystemExit(main())

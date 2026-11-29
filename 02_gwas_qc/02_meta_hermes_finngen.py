from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "common"))

import hf_config as C
import hf_io as IO
import hf_stats as S

def main() -> int:
    a = IO.read_table(C.work("gwas", "HERMES.qc.parquet"))
    b = IO.read_table(C.work("gwas", "FinnGen.qc.parquet"))
    a["CHR"] = a["CHR"].astype(str)
    b["CHR"] = b["CHR"].astype(str)
    a = a[a["rsid"].astype(str).str.startswith("rs")]
    b = b[b["rsid"].astype(str).str.startswith("rs")]
    print(f"HERMES rsID variants: {len(a):,} | FinnGen: {len(b):,}")

    m = a.merge(b, on="rsid", suffixes=("_h", "_f"))
    print(f"shared rsIDs: {len(m):,}")

    same = (m["EA_f"] == m["EA_h"]) & (m["OA_f"] == m["OA_h"])
    flip = (m["EA_f"] == m["OA_h"]) & (m["OA_f"] == m["EA_h"])
    keep = same | flip
    m = m[keep].copy()
    m["BETA_f2"] = np.where(same[keep], m["BETA_f"], -m["BETA_f"])
    print(f"allele-aligned: {len(m):,}")
    if m.empty:
        raise RuntimeError(
            "No shared, allele-aligned rsID variants were found between "
            "HERMES and FinnGen."
        )

    w_h = 1.0 / m["SE_h"] ** 2
    w_f = 1.0 / m["SE_f"] ** 2
    beta = (w_h * m["BETA_h"] + w_f * m["BETA_f2"]) / (w_h + w_f)
    se = np.sqrt(1.0 / (w_h + w_f))
    z = beta / se
    p = 2 * stats.norm.sf(np.abs(z))
    q = w_h * (m["BETA_h"] - beta) ** 2 + w_f * (m["BETA_f2"] - beta) ** 2
    q_p = stats.chi2.sf(q, 1)

    out = pd.DataFrame({
        "rsid": m["rsid"], "CHR": m["CHR_h"], "BP": m["BP_h"],
        "EA": m["EA_h"], "OA": m["OA_h"], "EAF": m["EAF_h"],
        "MAF": np.minimum(m["EAF_h"], 1 - m["EAF_h"]),
        "BETA": beta, "SE": se, "P": p, "N": m["N_h"] + m["N_f"],
        "Q": q, "Q_p": q_p,
    }).sort_values(["CHR", "BP"]).reset_index(drop=True)

    IO.write_table(out, C.work("gwas", "META_HERMES_FinnGen.qc.parquet"))
    qq = S.qq_data(out["P"].to_numpy())
    IO.write_table(qq, C.work("gwas", "META_HERMES_FinnGen.qq.tsv.gz"))
    lam = S.gc_lambda(out["P"].to_numpy())
    print(f"meta variants: {len(out):,}  lambda_GC={lam:.3f}  "
          f"GWS={int((out['P'] < 5e-8).sum())}  "
          f"suggestive={int((out['P'] < 1e-5).sum())}  "
          f"median Q_p={np.nanmedian(q_p):.3f}")
    return 0

if __name__ == "__main__":
    with IO.step_log("step01b_meta"):
        raise SystemExit(main())

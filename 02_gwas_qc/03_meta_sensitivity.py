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

KEY_LOCI = ["HFM_L004", "HFM_L011", "HFM_L013", "HFM_L041", "HFM_L016"]

def i2_from_q(q: float) -> float:

    if not np.isfinite(q) or q <= 1:
        return 0.0
    return float((q - 1) / q)


def align_beta_to_meta(ea: object, oa: object, beta: object,
                       meta_ea: object, meta_oa: object) -> tuple[float, str]:
    values = (ea, oa, meta_ea, meta_oa)
    if any(pd.isna(v) for v in values) or not np.isfinite(beta):
        return np.nan, "unmatched"
    ea = str(ea).upper()
    oa = str(oa).upper()
    meta_ea = str(meta_ea).upper()
    meta_oa = str(meta_oa).upper()
    if ea == meta_ea and oa == meta_oa:
        return float(beta), "same"
    if ea == meta_oa and oa == meta_ea:
        return -float(beta), "swap"
    return np.nan, "unmatched"


def main() -> int:
    cohort = sys.argv[1] if len(sys.argv) > 1 else "META_HERMES_FinnGen"
    meta = IO.read_table(C.work("gwas", f"{cohort}.qc.parquet"),
                         columns=["rsid", "CHR", "BP", "EA", "OA",
                                  "BETA", "SE", "P",
                                  "Q", "Q_p"])
    meta["CHR"] = meta["CHR"].astype(str)
    h = IO.read_table(C.work("gwas", "HERMES.qc.parquet"),
                      columns=["rsid", "EA", "OA", "BETA", "SE", "P"])
    f = IO.read_table(C.work("gwas", "FinnGen.qc.parquet"),
                      columns=["rsid", "EA", "OA", "BETA", "SE", "P"])
    h = h.drop_duplicates("rsid").set_index("rsid")
    f = f.drop_duplicates("rsid").set_index("rsid")
    loci = IO.read_table(C.work("finemap", f"loci_{cohort}.tsv"))
    loci["CHR"] = loci["CHR"].astype(str)

    rows = []
    for _, L in loci.iterrows():
        w = meta[(meta["CHR"] == L["CHR"])
                 & meta["BP"].between(int(L["start"]), int(L["end"]))]
        idx = meta[meta["rsid"] == L["index_rsid"]]
        if idx.empty:
            continue
        r = idx.iloc[0]
        q = float(r["Q"]) if np.isfinite(r["Q"]) else np.nan
        row = {
            "locus_id": L["locus_id"], "index_rsid": L["index_rsid"],
            "CHR": L["CHR"], "BP": int(r["BP"]),
            "meta_beta": float(r["BETA"]), "meta_p": float(r["P"]),
            "Q": q, "Q_p": float(r["Q_p"]) if np.isfinite(r["Q_p"]) else np.nan,
            "I2": i2_from_q(q),
            "n_window": int(len(w)),
            "n_window_I2_gt50": int((w["Q"].apply(i2_from_q) > 0.5).sum()),
            "I2_median_window": float(np.median(w["Q"].apply(i2_from_q))),
        }
        for name, tab in (("HERMES", h), ("FinnGen", f)):
            if L["index_rsid"] in tab.index:
                s = tab.loc[L["index_rsid"]]
                if isinstance(s, pd.DataFrame):
                    s = s.iloc[0]
                beta, alignment = align_beta_to_meta(
                    s["EA"], s["OA"], s["BETA"], r["EA"], r["OA"])
                row[f"{name}_beta"] = beta
                row[f"{name}_alignment"] = alignment
                row[f"{name}_p"] = float(s["P"])
            else:
                row[f"{name}_beta"] = np.nan
                row[f"{name}_alignment"] = "not_found"
                row[f"{name}_p"] = np.nan
        row["sign_agree"] = bool(
            np.isfinite(row["HERMES_beta"]) and np.isfinite(row["FinnGen_beta"])
            and np.sign(row["HERMES_beta"]) == np.sign(row["FinnGen_beta"]))
        rows.append(row)

    out = pd.DataFrame(rows)
    if out.empty:
        raise RuntimeError(
            "No loci could be matched to the meta-analysis for sensitivity checks."
        )
    path = C.out(f"meta_sensitivity_{cohort}.tsv")
    IO.write_table(out, path)
    summary = {
        "cohort": cohort,
        "n_loci": int(len(out)),
        "allele_alignment": "cohort_beta_aligned_to_meta_effect_allele",
        "I2_median": float(out["I2"].median()),
        "I2_q75": float(out["I2"].quantile(0.75)),
        "I2_max": float(out["I2"].max()),
        "n_loci_I2_gt50": int((out["I2"] > 0.5).sum()),
        "n_loci_Q_p_lt_0.05": int((out["Q_p"] < 0.05).sum()),
        "n_loci_sign_disagree": int((~out["sign_agree"]).sum()),
        "sign_agreement_fraction": float(out["sign_agree"].mean()),
        "key_loci": out[out["locus_id"].isin(KEY_LOCI)].to_dict("records"),
    }
    with open(C.out(f"meta_sensitivity_{cohort}.json"), "w",
              encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in summary.items() if k != "key_loci"},
                     indent=2, ensure_ascii=False))
    print("\nkey loci:")
    print(out[out["locus_id"].isin(KEY_LOCI)][
        ["locus_id", "index_rsid", "Q", "Q_p", "I2", "HERMES_beta",
         "HERMES_alignment", "FinnGen_beta", "FinnGen_alignment",
         "sign_agree"]].to_string(index=False))
    print("\nwrote", path)
    return 0

if __name__ == "__main__":
    with IO.step_log("step01c_meta_sensitivity"):
        raise SystemExit(main())

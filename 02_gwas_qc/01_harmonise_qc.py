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
import hf_stats as S

HERMES_SRC = os.path.join(C.DATA, "gwas", "HERMES_raw_Shah.tsv.gz")

def _hermes() -> pd.DataFrame:

    df = pd.read_csv(HERMES_SRC, sep="\t",
                     dtype={"SNP": str, "CHR": str, "A1": str, "A2": str})
    df = df.rename(columns={"SNP": "rsid", "CHR": "CHR", "BP": "BP",
                            "A1": "EA", "A2": "OA", "freq": "EAF",
                            "b": "BETA", "se": "SE", "p": "P", "N": "N"})
    df["CHR"] = df["CHR"].astype(str).str.replace("chr", "", regex=False)
    return df[["rsid", "CHR", "BP", "EA", "OA", "EAF", "BETA", "SE", "P", "N"]]

def _gwas_catalog_harmonised(path: str, default_n: float) -> pd.DataFrame:

    keep = {"hm_rsid", "hm_chrom", "hm_pos", "hm_effect_allele",
            "hm_other_allele", "hm_beta", "hm_effect_allele_frequency",
            "rsid", "chromosome", "base_pair_location", "effect_allele",
            "other_allele", "beta", "standard_error",
            "effect_allele_frequency", "p_value", "n", "variant_id"}
    df = pd.read_csv(path, sep="\t", dtype=str, usecols=lambda c: c in keep,
                     low_memory=False)
    ren = {"rsid": "rsid", "hm_rsid": "rsid",
           "chromosome": "CHR", "hm_chrom": "CHR",
           "base_pair_location": "BP", "hm_pos": "BP",
           "effect_allele": "EA", "hm_effect_allele": "EA",
           "other_allele": "OA", "hm_other_allele": "OA",
           "beta": "BETA", "hm_beta": "BETA",
           "effect_allele_frequency": "EAF",
           "hm_effect_allele_frequency": "EAF",
           "p_value": "P", "standard_error": "SE", "n": "N"}
    df = df.rename(columns=ren)
    df = df.loc[:, ~df.columns.duplicated()]
    if "N" not in df:
        df["N"] = default_n
    df["N"] = pd.to_numeric(df["N"], errors="coerce").fillna(default_n)
    for c in ("BP", "EAF", "BETA", "SE", "P"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["CHR"] = df["CHR"].astype(str)
    return df

def _finngen(path: str, default_n: float) -> pd.DataFrame:

    df = pd.read_csv(path, sep="\t", dtype=str, low_memory=False,
                     usecols=lambda c: c.lstrip("#") in {
                         "chrom", "pos", "ref", "alt", "af_alt", "beta",
                         "sebeta", "pval", "rsids"})
    df = df.rename(columns=lambda c: c.lstrip("#"))
    out = pd.DataFrame({
        "rsid": df.get("rsids", pd.Series(["NA"] * len(df))).astype(str).str.split(",").str[0],
        "CHR": df["chrom"].astype(str),
        "BP": pd.to_numeric(df["pos"], errors="coerce"),
        "EA": df["alt"].astype(str),
        "OA": df["ref"].astype(str),
        "EAF": pd.to_numeric(df["af_alt"], errors="coerce"),
        "BETA": pd.to_numeric(df["beta"], errors="coerce"),
        "SE": pd.to_numeric(df["sebeta"], errors="coerce"),
        "P": pd.to_numeric(df["pval"], errors="coerce"),
    })
    out["N"] = default_n
    return out

def qc(df: pd.DataFrame, name: str, n_expected: float) -> tuple[pd.DataFrame, list]:

    steps = []

    def _log(desc, d):
        steps.append({"cohort": name, "step": desc, "n_variants": int(len(d))})
        print(f"    {desc:<34s} {len(d):>12,}")

    _log("0_raw", df)
    df = df.copy()
    df["EA"] = df["EA"].astype(str).str.upper()
    df["OA"] = df["OA"].astype(str).str.upper()
    df["CHR"] = df["CHR"].astype(str).str.replace("chr", "", regex=False)
    df["CHR"] = df["CHR"].replace({"23": "X", "24": "Y", "25": "MT"})
    df["P"] = pd.to_numeric(df["P"], errors="coerce")
    df["EAF"] = pd.to_numeric(df["EAF"], errors="coerce")
    df["BETA"] = pd.to_numeric(df["BETA"], errors="coerce")
    df["SE"] = pd.to_numeric(df["SE"], errors="coerce")
    df["BP"] = pd.to_numeric(df["BP"], errors="coerce")
    df["N"] = pd.to_numeric(df["N"], errors="coerce").fillna(n_expected)

    df = df[df["CHR"].isin([str(c) for c in range(1, 23)])]
    _log("1_autosomes", df)

    need = ["CHR", "BP", "EA", "OA", "BETA", "SE", "P", "EAF"]
    df = df.dropna(subset=need)
    df = df[(df["SE"] > 0) & (df["P"] > 0) & (df["P"] <= 1)]
    _log("2_complete_records", df)

    ok_allele = df["EA"].str.len().eq(1) & df["OA"].str.len().eq(1)
    df = df[ok_allele & df["EA"].isin(list("ACGT")) & df["OA"].isin(list("ACGT"))]
    _log("3_biallelic_snv", df)

    df = df[(df["EAF"] > 0) & (df["EAF"] < 1)]
    df["MAF"] = np.minimum(df["EAF"], 1 - df["EAF"])
    df = df[df["MAF"] > C.MAF_MIN]
    _log("4_maf_gt_0.01", df)

    palindromic = ((df["EA"] == "A") & (df["OA"] == "T")) | \
                  ((df["EA"] == "T") & (df["OA"] == "A")) | \
                  ((df["EA"] == "C") & (df["OA"] == "G")) | \
                  ((df["EA"] == "G") & (df["OA"] == "C"))
    ambiguous = palindromic & df["EAF"].between(*C.PALINDROME_EAF)
    df = df[~ambiguous]
    _log("5_drop_ambiguous_palindromic", df)

    mhc = (df["CHR"] == C.MHC[0]) & df["BP"].between(C.MHC[1], C.MHC[2])
    df = df[~mhc]
    _log("6_drop_MHC", df)

    df = df.sort_values("P").drop_duplicates(subset=["CHR", "BP"], keep="first")
    _log("7_dedupe_position", df)

    lam = S.gc_lambda(df["P"].to_numpy())
    steps.append({"cohort": name, "step": "lambda_GC", "n_variants": round(lam, 4)})
    print(f"    lambda_GC = {lam:.4f}")

    out = df[["rsid", "CHR", "BP", "EA", "OA", "EAF", "MAF", "BETA", "SE",
              "P", "N"]].reset_index(drop=True)
    return out, steps

COHORTS = [
    ("HERMES", lambda: _hermes(), 977_323),
    ("FinnGen", lambda: _finngen(C.GWAS["FinnGen"], 0), 0),
    ("BBJ_HF", lambda: _gwas_catalog_harmonised(C.GWAS["BBJ_HF"], 213_828), 213_828),
    ("BBJ_HFrEF", lambda: _gwas_catalog_harmonised(C.GWAS["BBJ_HFrEF"], 200_000), 200_000),
    ("BBJ_HFpEF", lambda: _gwas_catalog_harmonised(C.GWAS["BBJ_HFpEF"], 200_000), 200_000),
    ("BBJ_HFnonisch", lambda: _gwas_catalog_harmonised(C.GWAS["BBJ_HFnonisch"], 200_000), 200_000),
    ("DCM", lambda: _gwas_catalog_harmonised(C.GWAS["DCM"], 1_861 + 300_000), 301_861),
]

def main() -> int:
    only = set(sys.argv[1].split(",")) if len(sys.argv) > 1 else None
    IO.env_versions()
    C.write_snapshot()
    all_steps, summary = [], {}
    for name, loader, n_exp in COHORTS:
        if only and name not in only:
            continue
        print(f"\n### {name}")
        src = {"HERMES": HERMES_SRC,
               "FinnGen": C.GWAS["FinnGen"]}.get(name)
        if name.startswith("BBJ") or name == "DCM":
            src = C.GWAS[name]
        if src and not os.path.exists(src):
            raise FileNotFoundError(f"Required GWAS input is missing: {src}")
        df = loader()
        if name == "FinnGen" and "N" in df and df["N"].max() == 0:

            df["N"] = 24_017 + 300_000
        qcdf, steps = qc(df, name, n_exp)
        IO.write_table(qcdf, C.work("gwas", f"{name}.qc.parquet"))
        qq = S.qq_data(qcdf["P"].to_numpy())
        IO.write_table(qq, C.work("gwas", f"{name}.qq.tsv.gz"))
        all_steps += steps
        lam = [s for s in steps if s["step"] == "lambda_GC"][0]["n_variants"]
        summary[name] = {
            "n_raw": steps[0]["n_variants"], "n_qc": int(len(qcdf)),
            "lambda_GC": lam,
            "n_gws_5e-8": int((qcdf["P"] < C.GWAS_P).sum()),
            "n_suggestive_1e-5": int((qcdf["P"] < C.GWAS_P_SUGGESTIVE).sum()),
            "n_expected": n_exp,
        }
        print(f"    -> {C.work('gwas', f'{name}.qc.parquet')}")

    if not summary:
        raise RuntimeError("No GWAS cohort was processed")
    IO.write_table(pd.DataFrame(all_steps), C.out("S1_gwas_qc.tsv"))
    print("\nsummary:")
    print(json.dumps(summary, indent=2))
    return 0

if __name__ == "__main__":
    with IO.step_log("step01_gwas_qc"):
        raise SystemExit(main())

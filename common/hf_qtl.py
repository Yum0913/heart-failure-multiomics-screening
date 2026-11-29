from __future__ import annotations

import os

import numpy as np
import pandas as pd

import hf_bgzf

COLS_EQTLCAT = ["variant", "r2", "pvalue", "trait_obj", "trait_id", "maf",
                "gene_id", "median_tpm", "beta", "se", "an", "ac",
                "chromosome", "position", "ref", "alt", "type", "rsid"]
COLS_GWASCAT = ["chromosome", "base_pair_location", "effect_allele",
                "other_allele", "beta", "standard_error",
                "effect_allele_frequency", "p_value", "variant_id", "rsid",
                "rs_id", "n", "hm_coordinate_conversion", "hm_code"]

_TABIX_CACHE: dict[str, hf_bgzf.TabixFile] = {}

def _tabix(path: str) -> hf_bgzf.TabixFile:
    if path not in _TABIX_CACHE:
        _TABIX_CACHE[path] = hf_bgzf.TabixFile(path)
    return _TABIX_CACHE[path]

def read_eqtlcat(path: str, chrom: str, start: int, end: int) -> pd.DataFrame:

    tb = _tabix(path)
    rows = []
    for line in tb.fetch(str(chrom), start - 1, end):
        f = line.split("\t")
        if len(f) < 18:
            continue
        try:
            allele_number = float(f[10])
            rows.append((f[6], int(f[13]), f[14], f[15], float(f[8]),
                         float(f[9]), float(f[5]), allele_number,
                         allele_number / 2.0, f[17]))
        except ValueError:
            continue
    if not rows:
        return pd.DataFrame(columns=[
            "feature", "pos", "ref", "alt", "beta", "se", "af",
            "an", "n", "rsid"])
    return pd.DataFrame(rows, columns=[
        "feature", "pos", "ref", "alt", "beta", "se", "af",
        "an", "n", "rsid"])

def read_gwascat_pqtl(path: str, chrom: str, start: int, end: int,
                      feature: str) -> pd.DataFrame:

    tb = _tabix(path)
    rows = []
    for line in tb.fetch(str(chrom), start - 1, end):
        f = line.split("\t")
        if len(f) < 12:
            continue
        try:
            rows.append((int(f[1]), f[2].upper(), f[3].upper(), float(f[4]),
                         float(f[5]), float(f[6]), float(f[11]), f[9]))
        except ValueError:
            continue
    if not rows:
        return pd.DataFrame(columns=["feature", "pos", "ref", "alt", "beta",
                                     "se", "af", "n", "rsid"])
    df = pd.DataFrame(rows, columns=["pos", "alt", "ref", "beta", "se", "af",
                                     "n", "rsid"])
    df.insert(0, "feature", feature)
    return df

def harmonise(gwas: pd.DataFrame, qtl: pd.DataFrame,
              drop_ambiguous: bool = True) -> pd.DataFrame:

    from hf_ld import COMPLEMENT
    q = qtl.drop_duplicates(subset=["pos"], keep="first").copy()
    q["_pos"] = q["pos"].astype(int)
    g = gwas.copy()
    g["_pos"] = g["BP"].astype(int)
    m = g.merge(q, on="_pos", suffixes=("_g", "_q"))
    if m.empty:
        return m
    sign = []
    keep = np.zeros(len(m), bool)
    for i, (ea, oa, alt, ref, af_q) in enumerate(
            zip(m["EA"], m["OA"], m["alt"], m["ref"], m["af"])):
        ea, oa, alt, ref = str(ea).upper(), str(oa).upper(), str(alt), str(ref)
        if drop_ambiguous and {ea, oa} in ({"A", "T"}, {"C", "G"}):
            keep[i] = False
            sign.append(0)
            continue
        if ea == alt and oa == ref:
            keep[i], s = True, 1
        elif ea == ref and oa == alt:
            keep[i], s = True, -1
        elif COMPLEMENT.get(ea) == alt and COMPLEMENT.get(oa) == ref:
            keep[i], s = True, 1
        elif COMPLEMENT.get(ea) == ref and COMPLEMENT.get(oa) == alt:
            keep[i], s = True, -1
        else:
            keep[i], s = False, 0
        sign.append(s)
    m = m.loc[keep].copy()
    m["beta2"] = m["beta"].to_numpy() * np.array(sign)[keep]
    m["se2"] = m["se"].to_numpy()
    m["snp"] = np.where(m["rsid"].astype(str).str.startswith("rs"),
                        m["rsid"], m["CHR"].astype(str) + ":" + m["_pos"].astype(str))
    return m.reset_index(drop=True)

def write_coloc_input(df: pd.DataFrame, path: str) -> str:

    cols = ["snp", "_pos", "BP19", "EA", "OA", "beta1", "se1", "beta2", "se2",
            "af", "maf_q", "n"]
    out = df.copy()
    out["an"] = out["an"] if "an" in out else np.nan
    cols.insert(11, "an")
    out["maf_q"] = np.minimum(out["af"], 1 - out["af"])
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    out[cols].to_csv(path, sep="\t", index=False)
    return path

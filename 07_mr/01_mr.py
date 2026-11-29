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
import hf_ld as LD
import hf_stats as S

MIN_INSTRUMENT_P = 5e-8
ALLELE_COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}


def align_outcome_effect(exposure_ea: str, exposure_oa: str,
                         outcome_ea: str, outcome_oa: str) -> tuple[int, str]:
    exposure_ea = str(exposure_ea).upper()
    exposure_oa = str(exposure_oa).upper()
    outcome_ea = str(outcome_ea).upper()
    outcome_oa = str(outcome_oa).upper()
    if exposure_ea == outcome_ea and exposure_oa == outcome_oa:
        return 1, "same"
    if exposure_ea == outcome_oa and exposure_oa == outcome_ea:
        return -1, "swap"
    if (ALLELE_COMPLEMENT.get(exposure_ea) == outcome_ea
            and ALLELE_COMPLEMENT.get(exposure_oa) == outcome_oa):
        return 1, "complement"
    if (ALLELE_COMPLEMENT.get(exposure_ea) == outcome_oa
            and ALLELE_COMPLEMENT.get(exposure_oa) == outcome_ea):
        return -1, "complement_swap"
    return 0, "ambiguous_or_mismatch"

def select_instruments(d: pd.DataFrame, reader: LD.PanelReader,
                       locus_chrom: str) -> tuple[pd.DataFrame, str]:

    d = d.copy()
    d["p_exp"] = 2 * stats.norm.sf(np.abs(d["beta2"] / d["se2"]))
    cand = d[d["p_exp"] < MIN_INSTRUMENT_P].sort_values("p_exp")
    if cand.empty:
        return cand, "no_genome_wide_cis_signal"
    if len(cand) == 1:
        return cand, "ok"

    positions = cand["BP19"].astype(int).to_numpy()
    lo, hi = int(positions.min() - 1), int(positions.max())
    reg = reader.region(locus_chrom, lo, hi)
    if reg.empty:
        return cand.head(1), "ld_unavailable_top_snp_only"
    by_pos = {}
    for i, p in enumerate(reg["pos"]):
        by_pos.setdefault(int(p), i)
    idx = [by_pos.get(p) for p in positions]
    if any(i is None for i in idx):
        return cand.head(1), "ld_partial_top_snp_only"
    R = LD.ld_matrix(np.vstack([reg["gt"].iloc[i] for i in idx])) ** 2
    keep, taken = [], np.zeros(len(cand), bool)
    for k in range(len(cand)):
        if taken[k]:
            continue
        keep.append(k)
        taken |= (R[k] > 0.01) & (np.abs(positions - positions[k]) <= 1_000_000)
    return cand.iloc[keep], "ok"

def mr_point(d: pd.DataFrame) -> dict:

    b_exp = d["beta2"].to_numpy(float)
    se_exp = d["se2"].to_numpy(float)
    b_out = d["beta1"].to_numpy(float)
    se_out = d["se1"].to_numpy(float)
    out = {"n_instruments": len(d)}
    out["F_mean"] = float(np.mean(b_exp ** 2 / se_exp ** 2))
    out["F_min"] = float(np.min(b_exp ** 2 / se_exp ** 2))
    if len(d) == 1:
        b, se = S.wald_ratio(b_exp[0], se_exp[0], b_out[0], se_out[0])
        out.update(method="Wald ratio", beta=b, se=se, Q=np.nan, Q_p=np.nan)
    else:
        b, se, Q, qp = S.ivw(b_exp, se_exp, b_out, se_out)
        out.update(method="IVW", beta=b, se=se, Q=Q, Q_p=qp)
        out.update(S.mr_egger(b_exp, se_exp, b_out, se_out))
    out["p"] = float(2 * stats.norm.sf(abs(out["beta"] / out["se"]))) \
        if out["se"] > 0 else np.nan
    k = int(np.argmin(np.abs(b_exp)))
    if "n_out" in d:
        out.update(S.steiger(
            b_exp[k], se_exp[k], b_out[k], se_out[k],
            n_exp=float(d["n"].iloc[0]) if "n" in d else 400.0,
            n_out=float(d["n_out"].iloc[0])))
    else:
        out.update(steiger_z=np.nan, steiger_p=np.nan,
                   steiger_correct=np.nan)
    return out

_REPL_CACHE: dict[str, pd.DataFrame] = {}

_META_N_CACHE: dict[str, pd.Series] = {}

def _meta_n(path: str) -> pd.Series:
    if path not in _META_N_CACHE:
        frame = IO.read_table(path, columns=["rsid", "N"])
        frame = frame.dropna(subset=["rsid", "N"])
        frame = frame[frame["rsid"].astype(str).str.startswith("rs")]
        _META_N_CACHE[path] = (
            frame.drop_duplicates("rsid", keep="first")
            .set_index("rsid")["N"]
            .astype(float)
        )
    return _META_N_CACHE[path]

def _replication_tables(cohorts: dict[str, str]) -> dict[str, pd.DataFrame]:
    for name, path in cohorts.items():
        if name in _REPL_CACHE or not os.path.exists(path):
            continue
        df = IO.read_table(path, columns=["rsid", "CHR", "BP", "EA", "OA",
                                          "EAF", "BETA", "SE", "P", "N"])
        df = df[df["rsid"].astype(str).str.startswith("rs")]
        _REPL_CACHE[name] = df.drop_duplicates("rsid").set_index("rsid")
        print(f"    loaded replication cohort {name}: {len(_REPL_CACHE[name]):,} rsIDs")
    return _REPL_CACHE

def lookup_replication(rsids: list[str], tables: dict[str, pd.DataFrame]) -> dict:
    want = [r for r in rsids if isinstance(r, str) and r.startswith("rs")]
    out = {}
    for name, tab in tables.items():
        hit = tab.reindex(want).dropna(subset=["BETA"])
        out[name] = hit
    return out

def main() -> int:
    which = sys.argv[1] if len(sys.argv) > 1 else "eqtl"
    COHORT = sys.argv[2] if len(sys.argv) > 2 else "HERMES"
    man_path = (C.work("qtl", f"coloc_{which}_manifest_{COHORT}.tsv"))
    man = IO.read_table(man_path)
    if man.empty:
        raise RuntimeError(f"No {which} colocalisation inputs: {man_path}")
    print(f"manifest={man_path} pairs={len(man)}")
    reader = LD.PanelReader("EUR")

    if COHORT == "META_HERMES_FinnGen":
        repl_names = ("BBJ_HF", "BBJ_HFrEF", "BBJ_HFpEF", "BBJ_HFnonisch", "DCM")
    else:
        repl_names = ("FinnGen", "BBJ_HF", "BBJ_HFrEF", "BBJ_HFpEF")
    n_map = _meta_n(C.work("gwas", f"{COHORT}.qc.parquet"))
    default_n_out = float(np.nanmedian(n_map.to_numpy(float)))
    repl = {k: C.work("gwas", f"{k}.qc.parquet") for k in repl_names}
    _replication_tables(repl)
    rows = []
    for _, m in man.iterrows():
        d = IO.read_table(m["file"])
        d = d[np.isfinite(d["beta2"]) & (d["se2"] > 0)
              & np.isfinite(d["beta1"]) & (d["se1"] > 0)]
        if len(d) < 30:
            continue
        inst, status = select_instruments(d, reader, str(m["CHR"]))
        if inst.empty:
            rows.append({"pair_id": m["pair_id"], "locus_id": m["locus_id"],
                         "tissue": m["tissue"], "feature": m["feature"],
                         "kind": m["kind"], "status": status})
            continue
        inst = inst.copy()
        mapped_n = pd.to_numeric(
            inst["snp"].astype(str).map(n_map), errors="coerce"
        ).to_numpy(float)
        inst["n_out"] = np.where(np.isfinite(mapped_n), mapped_n, default_n_out)
        r = mr_point(inst)
        r.update(pair_id=m["pair_id"], locus_id=m["locus_id"],
                 tissue=m["tissue"], feature=m["feature"], kind=m["kind"],
                 index_rsid=m["index_rsid"], status=status,
                 n_out=float(inst["n_out"].iloc[0]),
                 instrument_rsids=",".join(inst["snp"].tolist()[:20]))

        rep = lookup_replication(inst["snp"].tolist(), _REPL_CACHE)
        for name, tab in rep.items():
            hit = tab.loc[[s for s in inst["snp"] if s in tab.index]]
            if hit.empty:
                r[f"{name}_n"] = 0
                continue
            q = inst.set_index("snp").loc[hit.index]
            aligned_beta, aligned_se, codes, valid_snps = [], [], [], []
            for snp in hit.index:
                sign, code = align_outcome_effect(
                    q.loc[snp, "EA"], q.loc[snp, "OA"],
                    hit.loc[snp, "EA"], hit.loc[snp, "OA"],
                )
                codes.append(code)
                if sign:
                    aligned_beta.append(float(hit.loc[snp, "BETA"]) * sign)
                    aligned_se.append(float(hit.loc[snp, "SE"]))
                    valid_snps.append(snp)
            if not aligned_beta:
                r[f"{name}_n"] = 0
                r[f"{name}_alignment_code"] = ";".join(codes)
                r[f"{name}_direction_consistent"] = False
                continue
            b_out = np.asarray(aligned_beta, dtype=float)
            se_out = np.asarray(aligned_se, dtype=float)
            q_valid = q.loc[valid_snps]
            if len(b_out) == 1:
                b, se = S.wald_ratio(q_valid["beta2"].iloc[0],
                                     q_valid["se2"].iloc[0],
                                     float(b_out[0]), float(se_out[0]))
            else:
                b, se, _, _ = S.ivw(q_valid["beta2"].to_numpy(float),
                                    q_valid["se2"].to_numpy(float), b_out, se_out)
            r[f"{name}_beta"] = b
            r[f"{name}_se"] = se
            r[f"{name}_p"] = float(2 * stats.norm.sf(abs(b / se))) if se > 0 else np.nan
            r[f"{name}_aligned_beta"] = b
            r[f"{name}_aligned_se"] = se
            r[f"{name}_alignment_code"] = ";".join(codes)
            r[f"{name}_direction_consistent"] = bool(
                np.isfinite(r.get("beta", np.nan))
                and np.isfinite(b)
                and np.sign(b) == np.sign(r.get("beta", np.nan))
            )
            r[f"{name}_n"] = int(len(b_out))
        rows.append(r)
        print(f"  {m['pair_id']}: {r.get('method')} beta={r.get('beta'):+.3f} "
              f"p={r.get('p'):.2e} F={r.get('F_mean'):.0f} ({status})")

    res = pd.DataFrame(rows)
    if res.empty:
        raise RuntimeError(
            "No cis-MR result rows were generated from the colocalisation inputs."
        )
    if not res.empty and "p" in res:
        res["FDR"] = S.bh_fdr(res["p"])
        for nm in repl_names:
            col = f"{nm}_p"
            if col in res:
                res[f"replicated_{nm}"] = pd.to_numeric(
                    res[col], errors="coerce") < 0.05
        if "FinnGen_p" in res and "BBJ_HF_p" in res:
            res["replicated_any"] = (
                (pd.to_numeric(res["FinnGen_p"], errors="coerce") < 0.05)
                | (pd.to_numeric(res["BBJ_HF_p"], errors="coerce") < 0.05))
    out_path = C.work("mr", f"mr_{which}_{COHORT}.tsv")
    IO.write_table(res, out_path)
    print("wrote", out_path, "rows", len(res))
    if not res.empty and "FDR" in res:
        print("FDR<0.05:", int((res["FDR"] < 0.05).sum()),
              "| Steiger pass:", int(res["steiger_correct"].sum()),
              "/", len(res))
    return 0

if __name__ == "__main__":
    mr_kind = sys.argv[1] if len(sys.argv) > 1 else "eqtl"
    with IO.step_log(f"step07_mr_{mr_kind}"):
        raise SystemExit(main())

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

def collect(cohort: str) -> pd.DataFrame:
    pg = IO.read_table(C.work("mediation",
                              f"layer_attribution_per_gene_{cohort}.tsv"))
    pg = pg[pg["beta_same_variant"].astype(bool)]
    pg = pg.drop_duplicates(subset=["locus_id", "gene"])

    em = IO.read_table(C.work("qtl", f"coloc_eqtl_manifest_{cohort}.tsv"))
    pm = IO.read_table(C.work("qtl", f"coloc_pqtl_manifest_{cohort}.tsv"))
    e_by = {(r.locus_id, r.feature): r.file for r in em.itertuples()}
    p_by = {(r.locus_id, r.feature): r.file for r in pm.itertuples()}

    rows = []
    for _, row in pg.iterrows():
        key = (row["locus_id"], row["gene"])
        if key not in e_by or key not in p_by:
            continue
        try:
            e = IO.read_table(e_by[key],
                              columns=["_pos", "beta2", "se2"])
            p = IO.read_table(p_by[key],
                              columns=["_pos", "beta2", "se2"])
        except Exception:
            continue
        j = e.merge(p, on="_pos", suffixes=("_r", "_p"))
        j = j[(j["se2_r"] > 0) & (j["se2_p"] > 0)]
        if len(j) < 50:
            continue
        zr = (j["beta2_r"] / j["se2_r"]).abs().to_numpy()
        zp = (j["beta2_p"] / j["se2_p"]).abs().to_numpy()
        i_r = int(np.argmax(zr))
        i_p = int(np.argmax(zp))
        i_j = int(np.argmax(zr ** 2 + zp ** 2))
        rows.append({
            "locus_id": row["locus_id"], "gene": row["gene"],
            "z_rna_own": float(zr[i_r]), "z_prot_own": float(zp[i_p]),
            "z_rna_joint": float(zr[i_j]), "z_prot_joint": float(zp[i_j]),
            "dual_z": float(np.max(np.minimum(zr, zp))),
            "peak_dist_bp": int(abs(int(j["_pos"].iloc[i_r])
                                    - int(j["_pos"].iloc[i_p]))),
            "n_variants": int(len(j)),
        })
    d = pd.DataFrame(rows)
    if len(d):
        d["peak_dist_kb"] = d["peak_dist_bp"] / 1000.0
        d["z_own_min"] = d[["z_rna_own", "z_prot_own"]].min(axis=1)
    return d

def summarise(d: pd.DataFrame, label: str) -> dict:
    k = d["peak_dist_kb"].to_numpy()
    return {"subset": label, "n": int(len(k)),
            "median_kb": float(np.median(k)),
            "iqr_kb": [float(np.quantile(k, 0.25)),
                       float(np.quantile(k, 0.75))],
            "frac_gt_50kb": float((k > 50).mean())}

def main() -> int:
    cohort = sys.argv[1] if len(sys.argv) > 1 else "META_HERMES_FinnGen"
    d = collect(cohort)
    if not len(d):
        print("no pairs")
        return 1
    IO.write_table(d, C.work("mediation", f"peak_power_conditioning_{cohort}.tsv"))

    out = {"cohort": cohort, "n_pairs": int(len(d))}
    rows = [summarise(d, "all pairs")]
    for thr in (3.0, 4.0, 5.0, 6.0):
        s = d[d["z_own_min"] >= thr]
        if len(s) >= 5:
            rows.append(summarise(s, f"both layers' own |z| >= {thr:g}"))
    strong = d[(d["z_rna_own"] >= 5) & (d["z_prot_own"] >= 5)]
    if len(strong) >= 3:
        rows.append(summarise(strong, "both layers' own |z| >= 5"))

    tab = pd.DataFrame(rows)
    out["conditioning"] = tab.to_dict(orient="records")

    rho, p = stats.spearmanr(np.log10(d["peak_dist_kb"].clip(lower=0.1)),
                             d["z_own_min"])
    out["spearman_logdist_vs_zown_min"] = {"rho": float(rho),
                                           "p": float(p),
                                           "n": int(len(d))}
    rho2, p2 = stats.spearmanr(np.log10(d["peak_dist_kb"].clip(lower=0.1)),
                               d["dual_z"])
    out["spearman_logdist_vs_dual_z"] = {"rho": float(rho2),
                                         "p": float(p2),
                                         "n": int(len(d))}

    path = C.out(f"peak_power_conditioning_{cohort}.json")
    with open(path, "w", encoding="utf-8") as fh:
        import json
        json.dump(out, fh, indent=2)

    print(f"pairs: {len(d)}")
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nSpearman(log peak distance, min own |z|): "
          f"rho = {rho:.3f}, p = {p:.3g}")
    print(f"Spearman(log peak distance, dual_z):       "
          f"rho = {rho2:.3f}, p = {p2:.3g}")
    print(f"\nwrote {path}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

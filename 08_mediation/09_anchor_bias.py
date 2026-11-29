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

def load_pair(path: str) -> pd.DataFrame:
    d = IO.read_table(path)
    d = d[np.isfinite(d["beta2"]) & (d["se2"] > 0)].copy()
    d["z2"] = d["beta2"] / d["se2"]
    return d.set_index("snp")[["beta2", "z2"]]

def main() -> int:
    cohort = sys.argv[1] if len(sys.argv) > 1 else "META_HERMES_FinnGen"

    pairs = IO.read_table(C.work("mediation",
                                 f"common_variant_buffering_{cohort}.tsv"))
    power = IO.read_table(C.work(
        "mediation", f"peak_power_conditioning_{cohort}.tsv"))
    power = power.drop_duplicates(subset=["locus_id", "gene"])
    eqtl = IO.read_table(C.work("qtl", f"coloc_eqtl_manifest_{cohort}.tsv"))
    pqtl = IO.read_table(C.work("qtl", f"coloc_pqtl_manifest_{cohort}.tsv"))
    pmap = {(r["locus_id"], r["feature"]): r["file"] for _, r in pqtl.iterrows()}

    anchor_path = C.work("mediation", f"anchor_bias_{cohort}.tsv")
    if os.path.exists(anchor_path):
        t = IO.read_table(anchor_path)
    else:
        rows = []
        for _, p in pairs.iterrows():
            key = (p["locus_id"], p["gene"])
            cand = eqtl[
                (eqtl["locus_id"] == key[0]) & (eqtl["feature"] == key[1])]
            if key not in pmap or cand.empty:
                continue
            try:
                prot = load_pair(pmap[key])
            except Exception:
                continue
            best = None
            for _, e in cand.iterrows():
                try:
                    rna = load_pair(e["file"])
                except Exception:
                    continue
                common = rna.index.intersection(prot.index)
                if len(common) < 30:
                    continue
                r = rna.loc[common]
                lead = r["z2"].abs().idxmax()
                zmax = float(abs(r.loc[lead, "z2"]))
                if best is None or zmax > best["z_rna_lead"]:
                    joint = (
                        r["z2"] ** 2 + prot.loc[common, "z2"] ** 2
                    ).idxmax()
                    best = {
                        "locus_id": key[0], "gene": key[1],
                        "tissue": e["tissue"],
                        "rna_lead_snp": lead,
                        "beta_rna_lead": float(r.loc[lead, "beta2"]),
                        "beta_prot_lead": float(prot.loc[lead, "beta2"]),
                        "z_prot_lead": float(prot.loc[lead, "z2"]),
                        "z_rna_lead": zmax,
                        "beta_rna_joint": float(r.loc[joint, "beta2"]),
                        "beta_prot_joint": float(prot.loc[joint, "beta2"]),
                    }
            if best:
                rows.append(best)
        t = pd.DataFrame(rows)
    if t.empty:
        raise RuntimeError(
            "No matched RNA/protein pairs were available for anchor-bias analysis."
        )
    lead_ratio = (t["beta_prot_lead"].abs() / t["beta_rna_lead"].abs())
    joint_ratio = (t["beta_prot_joint"].abs() / t["beta_rna_joint"].abs())
    canon = pairs.set_index(["locus_id", "gene"])["ratio"]
    canon = t.set_index(["locus_id", "gene"]).index.map(canon)
    pg = IO.read_table(C.work(
        "mediation", f"layer_attribution_per_gene_{cohort}.tsv"))
    pg = pg[pg["beta_same_variant"].astype(bool)]
    pg = pg.drop_duplicates(subset=["locus_id", "gene"])
    canonical_ratio = (
        pg["beta_protein"].abs() / pg["beta_RNA"].abs()
    ).replace([np.inf, -np.inf], np.nan).dropna()
    canonical_ci = S.bootstrap_ci(
        canonical_ratio.to_numpy(float), stat=np.median,
        n_boot=C.N_BOOT, seed=C.SEED)
    summary = {
        "cohort": cohort,
        "n_pairs": int(len(t)),
        "analysis_scope": (
            "Anchor metrics use the strongest available eQTL record per "
            "gene-locus pair. canonical_joint uses the preselected "
            "gene-locus records in layer_attribution_per_gene."
        ),
        "rna_lead": {
            "median_ratio": float(lead_ratio.median()),
            "fraction_below_one": float((lead_ratio < 1).mean()),
            "median_protein_abs_z": float(t["z_prot_lead"].abs().median()),
            "median_rna_abs_z": float(t["z_rna_lead"].abs().median()),
        },
        "joint_peak": {
            "median_ratio": float(joint_ratio.median()),
            "fraction_above_one": float((joint_ratio > 1).mean()),

            "median_ratio_canonical": float(
                pairs["ratio"].median()),
        },
        "protein_own_peak_median_abs_z": float(
            power["z_prot_own"].abs().median()),
        "canonical_joint": {
            "n": int(len(canonical_ratio)),
            "median_ratio": float(canonical_ratio.median()),
            "median_ratio_ci_low": canonical_ci["lo"],
            "median_ratio_ci_high": canonical_ci["hi"],
            "fraction_above_one": float((canonical_ratio > 1).mean()),
            "source": "layer_attribution_per_gene",
            "bootstrap_unit": "locus_id x gene",
            "n_boot": int(C.N_BOOT),
            "seed": int(C.SEED),
            "ci_method": "percentile",
        },
    }
    path = C.out(f"anchor_bias_{cohort}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    IO.write_table(t, C.work("mediation", f"anchor_bias_{cohort}.tsv"))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("written:", path)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

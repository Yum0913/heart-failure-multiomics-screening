from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "common"))

import hf_config as C
import hf_io as IO


def main() -> int:
    cohort = sys.argv[1] if len(sys.argv) > 1 else "META_HERMES_FinnGen"
    source = C.out(f"S2_locus_layers_{cohort}.tsv")
    tab = IO.read_table(source)
    required = {
        "locus_id", "gene", "class", "beta_same_variant",
        "beta_rna_joint", "beta_prot_joint",
        "z_rna_joint", "z_prot_joint", "dual_z",
        "peak_dist_bp", "PP.H4_eQTL", "BFI", "ratio_joint",
    }
    missing = sorted(required.difference(tab.columns))
    if missing:
        raise KeyError("Missing required columns in S2 table: "
                       + ", ".join(missing))

    pairs = tab.loc[tab["beta_same_variant"].astype(bool)].copy()
    pairs = (pairs.sort_values("PP.H4_eQTL", ascending=False)
             .drop_duplicates(["locus_id", "gene"], keep="first"))
    out = pd.DataFrame({
        "locus_id": pairs["locus_id"],
        "gene": pairs["gene"],
        "locus_class": pairs["class"],
        "snp": np.nan,
        "beta_RNA": pairs["beta_rna_joint"],
        "beta_protein": pairs["beta_prot_joint"],
        "z_RNA_joint": pairs["z_rna_joint"],
        "z_protein_joint": pairs["z_prot_joint"],
        "dual_z": pairs["dual_z"],
        "peak_dist_bp": pairs["peak_dist_bp"],
        "PP.H4_eQTL": pairs["PP.H4_eQTL"],
        "BFI": pairs["BFI"],
        "ratio": pairs["ratio_joint"],
    })
    path = C.work("mediation", f"common_variant_buffering_{cohort}.tsv")
    IO.write_table(out, path)
    print(f"common-variant buffering pairs: {len(out)}")
    print("wrote", path)
    return 0


if __name__ == "__main__":
    with IO.step_log("step08a_common_variant_buffering"):
        raise SystemExit(main())

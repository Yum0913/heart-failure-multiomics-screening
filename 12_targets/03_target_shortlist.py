from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "common"))
import hf_config as C
import hf_genes as GN
import hf_io as IO

def main() -> int:
    cohort = sys.argv[1] if len(sys.argv) > 1 else "META_HERMES_FinnGen"
    tgt = IO.read_table(C.out(f"final_targets_{cohort}.tsv"))
    med = IO.read_table(C.work("mediation",
                               f"layer_attribution_per_gene_{cohort}.tsv"))
    pw = IO.read_table(C.work("mediation",
                              f"peak_power_conditioning_{cohort}.tsv"))
    gt = GN.load()
    sym = dict(zip(gt["gene_id"], gt["symbol"]))

    med = med.assign(symbol=med["gene"].map(sym))
    key = ["locus_id", "symbol"]
    med["_rna"] = med["PP.H4_eQTL"].fillna(0)
    med["_prot"] = med["PP.H4_pQTL"].fillna(0)
    med["_fdr"] = med["MR_RNA_FDR"].fillna(1)
    med["_rna_evidence"] = ((med["_rna"] >= C.COLOC_PPH4)
                            | (med["_fdr"] < C.FDR)).astype(int)
    med["_same"] = med["beta_same_variant"].astype(bool)

    med = med.sort_values(["_rna_evidence", "_same", "_prot", "_rna", "_fdr"],
                          ascending=[False, False, False, False, True]) \
             .drop_duplicates(subset=key)
    pw = pw.assign(symbol=pw["gene"].map(sym))

    t = tgt.dropna(subset=["symbol"]).copy()
    t = t.merge(med[key + ["class_shared_peak", "peak_dist_kb", "dual_z"]],
                on=key, how="left")
    t = t.merge(pw[key + ["z_own_min"]], on=key, how="left")
    t["shared_peak_direction"] = np.select(
        [
            t["class_shared_peak"].astype(str).eq("same_peak_opposite"),
            t["class_shared_peak"].astype(str).str.startswith("same_peak_"),
        ],
        ["Opposite", "Concordant"],
        default="Not applicable/not evaluated",
    )

    steps = [{
        "step": "00 all gene-locus candidates",
        "rows": int(len(tgt)),
        "genes": int(tgt["gene"].nunique()),
        "druggable": None,
        "note": "All gene-locus candidate rows; 1,023 rows have symbols",
    }]

    def step(name, mask, note):
        steps.append({"step": name, "rows": int(mask.sum()),
                      "genes": int(t.loc[mask, "symbol"].nunique()),
                      "druggable": int((mask & t["druggable"]).sum()),
                      "note": note})
        return mask

    m0 = pd.Series(True, index=t.index)
    step("0 symbol-resolved candidate rows", m0,
         "Candidate rows with resolvable gene symbols")

    rna_ok = (t["PP.H4_eQTL"].fillna(0) >= C.COLOC_PPH4) | \
             (t["MR_RNA_FDR"].fillna(1) < C.FDR)
    m1 = step("1 RNA-layer evidence present", rna_ok,
              "RNA-layer colocalisation or significant cis-MR")

    prot_measurable = t["PP.H4_pQTL"].notna()
    m2 = step("2 protein layer measurable", m1 & prot_measurable,
              "A cis-pQTL test exists for the same gene")

    shared = t["class_shared_peak"].astype(str).str.startswith("same_peak")
    m3 = step("3 effect ratio at maximum combined-z variant",
              m2 & shared,
              "Effect ratio uses the maximum combined z-squared variant")

    pw_ok = t["z_own_min"].fillna(0) >= C.POWER_Z_MIN
    m4 = step("4 both-layer power check", m3 & pw_ok,
              "Both layers have own |z| >= 4")

    drug = t["druggable"].fillna(False).astype(bool) | \
        t["approved_drug"].notna() | (t["n_known_drugs"].fillna(0) > 0)
    step("5 druggable / known drug", m4 & drug,
         "Druggable or has a known/approved drug")

    A = t.loc[m4].copy()
    rna_coloc = A["PP.H4_eQTL"].fillna(0) >= C.COLOC_PPH4
    prot_coloc = A["PP.H4_pQTL"].fillna(0) >= C.COLOC_PPH4
    mr_sig = A["MR_RNA_FDR"].fillna(1) < C.FDR
    cross = A["cross_ancestry_replicated"].fillna(False).astype(bool)
    A["protein_coloc"] = prot_coloc.to_numpy()
    A["evidence_path"] = np.where(
        (rna_coloc | prot_coloc) & mr_sig, "coloc+MR",
        np.where(rna_coloc | prot_coloc, "coloc_only",
                 np.where(mr_sig, "MR_only", "none")))
    evidence = pd.DataFrame({
        "RNA coloc": rna_coloc.to_numpy(),
        "protein coloc": prot_coloc.to_numpy(),
        "cis-MR": mr_sig.to_numpy(),
        "cross-ancestry": cross.to_numpy(),
    }, index=A.index)
    A["n_evidence_dimensions"] = evidence.sum(axis=1).astype(int)
    A["evidence_dimensions"] = evidence.apply(
        lambda row: "; ".join(row.index[row.to_numpy()]), axis=1)
    A["shortlist_tier"] = np.where(
        A["n_evidence_dimensions"] >= 2,
        "A1_multi_evidence",
        "A2_single_evidence",
    )

    B = t.loc[m1 & ~m4 & drug].copy()
    B["shortlist_tier"] = "B_protein_support_limited"
    b_evidence = pd.DataFrame({
        "RNA coloc": (B["PP.H4_eQTL"].fillna(0) >= C.COLOC_PPH4).to_numpy(),
        "protein coloc": (B["PP.H4_pQTL"].fillna(0) >= C.COLOC_PPH4).to_numpy(),
        "cis-MR": (B["MR_RNA_FDR"].fillna(1) < C.FDR).to_numpy(),
        "cross-ancestry": B["cross_ancestry_replicated"]
        .fillna(False).astype(bool).to_numpy(),
    }, index=B.index)
    B["n_evidence_dimensions"] = b_evidence.sum(axis=1).astype(int)
    B["evidence_dimensions"] = b_evidence.apply(
        lambda row: "; ".join(row.index[row.to_numpy()]), axis=1)
    short = pd.concat([A, B], ignore_index=True)

    cols = ["shortlist_tier", "n_evidence_dimensions", "evidence_dimensions",
            "evidence_path", "protein_coloc", "locus_id", "symbol", "class",
            "cell_type", "class_shared_peak", "shared_peak_direction",
            "PP.H4_eQTL", "PP.H4_pQTL", "MR_RNA_beta", "MR_RNA_FDR",
            "peak_dist_kb", "dual_z", "z_own_min", "cross_ancestry_replicated",
            "cross_ancestry_layer", "cross_ancestry_cohorts",
            "n_known_drugs", "approved_drug", "hf_assoc_score", "druggable"]
    cols = [c for c in cols if c in short.columns]
    order = {"A1_multi_evidence": 0, "A2_single_evidence": 1,
             "B_protein_support_limited": 2}
    short = (short.assign(_o=short["shortlist_tier"].map(order))
                  .sort_values(["_o", "PP.H4_pQTL", "PP.H4_eQTL"],
                               ascending=False))

    row_path = C.work("mediation", f"target_shortlist_rows_{cohort}.tsv")
    loci_by_gene = (short.groupby("symbol")["locus_id"]
                    .apply(lambda s: "/".join(sorted(set(s)))))
    row_tab = short[cols].copy()
    row_tab["loci"] = row_tab["symbol"].map(loci_by_gene)
    gene_tab = row_tab.drop_duplicates("symbol").copy()
    gene_tab["loci"] = gene_tab["symbol"].map(loci_by_gene)
    IO.write_table(gene_tab, C.out(f"target_shortlist_{cohort}.tsv"))
    IO.write_table(row_tab, C.out(f"target_shortlist_rows_{cohort}.tsv"))
    IO.write_table(row_tab, row_path)

    mr = IO.read_table(C.work("mr", f"mr_eqtl_{cohort}.tsv"))
    mr = mr.assign(symbol=mr["feature"].map(sym)).dropna(subset=["symbol"])
    eqtl_top = list(dict.fromkeys(mr.sort_values("p")["symbol"]))
    integrated_shortlist = list(dict.fromkeys(
        short.sort_values(["shortlist_tier", "PP.H4_pQTL"],
                          ascending=[True, False])["symbol"]))
    overlap = {}
    for n in (10, 20, 50):
        a, b = set(integrated_shortlist[:n]), set(eqtl_top[:n])
        overlap[f"top{n}"] = {
            "integrated_n": len(a), "eqtl_mr_n": len(b),
            "shared": len(a & b),
            "integrated_only": sorted(a - b),
            "eqtl_mr_only": sorted(b - a),
        }

    out = {"cohort": cohort, "funnel": steps,
           "shortlist_rows": int(len(short)),
           "shortlist_genes": int(short["symbol"].nunique()),
           "shortlist_tier_row_counts":
               short["shortlist_tier"].value_counts().to_dict(),
           "shortlist_tier_genes":
               short.groupby("shortlist_tier")["symbol"].nunique().to_dict(),
           "shortlist_tier_counts":
               short.groupby("shortlist_tier")["symbol"].nunique().to_dict(),
           "overlap_with_single_layer": overlap,
           "shortlist_druggable": int(short["druggable"].fillna(False).sum())}
    json_path = C.out(f"target_shortlist_{cohort}.json")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=2, ensure_ascii=False)
    print(pd.DataFrame(steps).to_string(index=False))
    print(f"\nshortlist: {len(short)} rows / {short['symbol'].nunique()} genes "
          f"({out['shortlist_tier_counts']})")
    print(f"top20 overlap with single-layer eQTL-MR: "
          f"{overlap['top20']['shared']}/20")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

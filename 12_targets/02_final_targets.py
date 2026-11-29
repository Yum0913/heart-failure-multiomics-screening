from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "common"))

import hf_config as C
import hf_genes as GN
import hf_io as IO

REPLICATION_COHORTS = (
    "BBJ_HF", "BBJ_HFrEF", "BBJ_HFpEF", "BBJ_HFnonisch", "DCM",
)

def layer_annotation(tab: pd.DataFrame, locus_id: str, gene: str,
                     prefix: str) -> tuple[dict, pd.DataFrame]:
    if tab.empty:
        return {}, pd.DataFrame()
    hit = tab[(tab["locus_id"] == locus_id) & (tab["feature"] == gene)].copy()
    if hit.empty:
        return {}, hit
    out = {}
    for repl_name in REPLICATION_COHORTS:
        p_col = f"{repl_name}_p"
        if p_col in hit:
            out[f"{prefix}_{p_col}"] = hit[p_col].iloc[0]
        beta_col = f"{repl_name}_aligned_beta"
        se_col = f"{repl_name}_aligned_se"
        direction_col = f"{repl_name}_direction_consistent"
        code_col = f"{repl_name}_alignment_code"
        if beta_col in hit:
            out[f"{prefix}_{beta_col}"] = hit[beta_col].iloc[0]
        if se_col in hit:
            out[f"{prefix}_{se_col}"] = hit[se_col].iloc[0]
        if direction_col in hit:
            out[f"{prefix}_{direction_col}"] = hit[direction_col].iloc[0]
        if code_col in hit:
            out[f"{prefix}_{code_col}"] = hit[code_col].iloc[0]
    return out, hit

def _oget(row, key, default=None):

    if row is None:
        return default
    try:
        v = row[key]
    except Exception:
        return default
    return default if pd.isna(v) else v

def main() -> int:
    cohort = sys.argv[1] if len(sys.argv) > 1 else "META_HERMES_FinnGen"
    per_gene = C.work("mediation", f"layer_attribution_per_gene_{cohort}.tsv")
    if not os.path.exists(per_gene):
        raise FileNotFoundError(
            "Missing per-gene evidence table. Run "
            "08_mediation/01_layer_classification.py first: " + per_gene
        )
    g = pd.read_csv(per_gene, sep="\t")
    gt = GN.load()
    sym = dict(zip(gt["gene_id"], gt["symbol"]))
    cell = {}
    ct = C.work("celltype", "locus_celltype_assignment.tsv")
    if os.path.exists(ct):
        c = pd.read_csv(ct, sep="\t")
        cell = dict(zip(c["locus_id"], c["cell_type"]))

    ot = pd.DataFrame()
    cache = C.work("targets", "opentargets_cache.tsv")
    if os.path.exists(cache):
        ot = pd.read_csv(cache, sep="\t")

    mr_p = C.work("mr", f"mr_pqtl_{cohort}.tsv")
    mr_e = C.work("mr", f"mr_eqtl_{cohort}.tsv")
    mp = pd.read_csv(mr_p, sep="\t") if os.path.exists(mr_p) else pd.DataFrame()
    me = pd.read_csv(mr_e, sep="\t") if os.path.exists(mr_e) else pd.DataFrame()

    rows = []
    for _, r in g.iterrows():
        gene = str(r["gene"])
        s = sym.get(gene, "")
        o = ot[ot["symbol"] == s]
        o = o.iloc[0] if len(o) else None
        rep = {}
        rna_rep, rna_hits = layer_annotation(
            me, r["locus_id"], gene, "RNA")
        protein_rep, protein_hits = layer_annotation(
            mp, r["locus_id"], gene, "protein")
        rep.update(rna_rep)
        rep.update(protein_rep)

        nominal_layers = []
        supported_layers = []
        nominal_cohorts = set()
        supported_cohorts = set()
        for prefix, hit in (("RNA", rna_hits), ("protein", protein_hits)):
            if hit.empty:
                continue
            pcols = [f"{c}_p" for c in REPLICATION_COHORTS
                     if f"{c}_p" in hit]
            if any(pd.to_numeric(hit[c], errors="coerce").lt(0.05).any()
                   for c in pcols):
                nominal_layers.append(prefix)
            supported = False
            for repl_name in REPLICATION_COHORTS:
                p_col = f"{repl_name}_p"
                d_col = f"{repl_name}_direction_consistent"
                if p_col not in hit or d_col not in hit:
                    continue
                p_ok = pd.to_numeric(
                    hit[p_col], errors="coerce").fillna(1).lt(0.05)
                direction_ok = pd.to_numeric(
                    hit[d_col], errors="coerce").fillna(0).astype(bool)
                if p_ok.any():
                    nominal_cohorts.add(repl_name)
                if (p_ok & direction_ok).any():
                    supported_cohorts.add(repl_name)
                    supported = True
            if supported:
                supported_layers.append(prefix)

        for repl_name in REPLICATION_COHORTS:
            legacy = f"{repl_name}_p"
            rna_field = f"RNA_{legacy}"
            protein_field = f"protein_{legacy}"
            if protein_field in rep:
                rep[legacy] = rep[protein_field]
                rep[f"{legacy}_source"] = "protein"
            elif rna_field in rep:
                rep[legacy] = rep[rna_field]
                rep[f"{legacy}_source"] = "RNA"
        rows.append({
            "locus_id": r["locus_id"], "gene": gene, "symbol": s,
            "cell_type": cell.get(r["locus_id"], ""),
            "class": r["class"],
            "beta_same_variant": bool(r["beta_same_variant"]),
            "BFI": r["BFI"],
            "PP.H4_eQTL": r["PP.H4_eQTL"], "PP.H4_pQTL": r["PP.H4_pQTL"],
            "MR_RNA_beta": r.get("MR_RNA_beta"), "MR_RNA_FDR": r.get("MR_RNA_FDR"),
            "MR_protein_beta": r.get("MR_protein_beta"),
            "MR_protein_p": r.get("MR_protein_p"),
            "n_instruments": r.get("n_instruments"), "F_mean": r.get("F_mean"),
            "tractability_sm": _oget(o, "tract_sm_approved"),
            "tractability_ab": _oget(o, "tract_ab_approved"),
            "n_known_drugs": _oget(o, "n_known_drugs"),
            "approved_drug": _oget(o, "approved_drugs", ""),
            "max_clinical_stage": _oget(o, "max_clinical_stage", ""),
            "hf_assoc_score": _oget(o, "hf_assoc_score"),
            "cross_ancestry_nominal": bool(nominal_layers),
            "cross_ancestry_replicated": bool(supported_layers),
            "cross_ancestry_layer": ";".join(supported_layers),
            "cross_ancestry_nominal_layer": ";".join(nominal_layers),
            "cross_ancestry_cohorts": ";".join(
                sorted(supported_cohorts)),
            "cross_ancestry_nominal_cohorts": ";".join(
                sorted(nominal_cohorts)),
            **rep,
        })
    out = pd.DataFrame(rows)

    out["_same"] = out["beta_same_variant"].astype(bool)
    out["_prot"] = pd.to_numeric(out["PP.H4_pQTL"], errors="coerce").fillna(0)
    out["_rna"] = pd.to_numeric(out["PP.H4_eQTL"], errors="coerce").fillna(0)
    out["_fdr"] = pd.to_numeric(out["MR_RNA_FDR"], errors="coerce").fillna(1)
    out["_rna_ok"] = ((out["_rna"] >= C.COLOC_PPH4)
                      | (out["_fdr"] < C.FDR)).astype(int)
    out = (out.sort_values(["_rna_ok", "_same", "_prot", "_rna", "_fdr"],
                           ascending=[False, False, False, False, True])
           .drop_duplicates(subset=["locus_id", "gene"], keep="first"))
    out = out.drop(columns=["_same", "_prot", "_rna", "_fdr", "_rna_ok"],
                   errors="ignore")
    out = out.sort_values(["class", "PP.H4_pQTL", "MR_RNA_FDR"],
                          ascending=[True, False, True])

    prot = pd.to_numeric(out["PP.H4_pQTL"], errors="coerce").fillna(0) >= C.COLOC_PPH4
    rna = pd.to_numeric(out["PP.H4_eQTL"], errors="coerce").fillna(0) >= C.COLOC_PPH4
    mrf = pd.to_numeric(out["MR_RNA_FDR"], errors="coerce") < C.FDR
    rep = out["cross_ancestry_replicated"].astype(bool)
    out["composite_evidence_class"] = np.select(
        [prot & (rna | mrf), (rna & mrf) | rep, rna | mrf],
        ["tier1_cross_layer", "tier2_composite", "tier3_single_layer"],
        default="tier4_nominal")
    out["druggable"] = (out["approved_drug"].fillna("") != "") | \
        (pd.to_numeric(out["n_known_drugs"], errors="coerce").fillna(0) > 0) | \
        (out["tractability_sm"].astype(str).str.lower() == "true") | \
        (out["tractability_ab"].astype(str).str.lower() == "true")
    IO.write_table(out, C.out(f"final_targets_{cohort}.tsv"))
    cross_rows = []
    for target in out.itertuples():
        for prefix, table in (("RNA", me), ("protein", mp)):
            hit = table[
                (table["locus_id"] == target.locus_id)
                & (table["feature"] == target.gene)
            ]
            if hit.empty:
                continue
            for row in hit.itertuples():
                for repl_cohort in REPLICATION_COHORTS:
                    p_col = f"{repl_cohort}_p"
                    if not hasattr(row, p_col) or pd.isna(getattr(row, p_col)):
                        continue
                    p_value = float(getattr(row, p_col))
                    beta_col = f"{repl_cohort}_aligned_beta"
                    se_col = f"{repl_cohort}_aligned_se"
                    code_col = f"{repl_cohort}_alignment_code"
                    dir_col = f"{repl_cohort}_direction_consistent"
                    direction = bool(getattr(row, dir_col)) \
                        if hasattr(row, dir_col) else False
                    cross_rows.append({
                        "locus_id": target.locus_id,
                        "gene": target.gene,
                        "symbol": target.symbol,
                        "layer": prefix,
                        "tissue": getattr(row, "tissue", ""),
                        "pair_id": getattr(row, "pair_id", ""),
                        "replication_cohort": repl_cohort,
                        "nominal_p": p_value,
                        "aligned_beta": getattr(row, beta_col, np.nan)
                        if hasattr(row, beta_col) else np.nan,
                        "aligned_se": getattr(row, se_col, np.nan)
                        if hasattr(row, se_col) else np.nan,
                        "alignment_code": getattr(row, code_col, "")
                        if hasattr(row, code_col) else "",
                        "direction_consistent": direction,
                        "nominal_supported": p_value < 0.05,
                        "directional_supported": p_value < 0.05 and direction,
                    })
    cross = pd.DataFrame(cross_rows)
    IO.write_table(cross, C.out("cross_ancestry_replication.tsv"))
    print(f"targets: {len(out)}  classes: {out['class'].value_counts().to_dict()}")
    print("composite evidence classes:",
          out["composite_evidence_class"].value_counts().to_dict())
    print(f"cross-ancestry replicated: {int(out['cross_ancestry_replicated'].sum())}")
    print(f"cross-ancestry nominal: {int(out['cross_ancestry_nominal'].sum())}")
    print(f"druggable: {int(out['druggable'].sum())}")
    print("wrote", C.out(f"final_targets_{cohort}.tsv"))
    return 0

if __name__ == "__main__":
    with IO.step_log("step12b_final_targets"):
        raise SystemExit(main())

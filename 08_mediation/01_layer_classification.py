from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "common"))

import hf_config as C
import hf_io as IO

CLASSES = ["protein-first", "transcription", "buffered", "opposite"]

def classify(pph4_rna, pph4_prot, b_rna, b_prot, mr_rna, mr_prot,
             bfi, mr_rna_fdr=np.nan, mr_prot_fdr=np.nan) -> str:

    rna_coloc = pph4_rna >= C.COLOC_PPH4
    prot_coloc = (np.isfinite(pph4_prot) and pph4_prot >= C.COLOC_PPH4)
    if rna_coloc and prot_coloc:
        if np.isfinite(b_rna) and np.isfinite(b_prot) and b_rna != 0 \
                and np.sign(b_rna) != np.sign(b_prot):
            return "opposite"
        if np.isfinite(bfi) and bfi < C.BFI_PROTEIN_DOMINANT:
            return "protein-first"
        return "transcription"
    if rna_coloc and not prot_coloc:
        return "discordant"
    if prot_coloc and not rna_coloc:
        return "protein-first"
    return "unclassified"

def classify_at_shared_peak(peak_dist_bp, dual_z, b_rna, b_prot, bfi,
                            shared_kb: float = C.SHARED_DIST_KB,
                            dual_z_min: float = C.POWER_Z_MIN):

    if not (np.isfinite(peak_dist_bp) and np.isfinite(dual_z)):
        return "not_evaluable"
    if peak_dist_bp > shared_kb * 1000 or dual_z < dual_z_min:
        return "distinct_peaks"
    if np.isfinite(b_rna) and np.isfinite(b_prot) and b_rna != 0 \
            and np.sign(b_rna) != np.sign(b_prot):
        return "same_peak_opposite"
    if np.isfinite(bfi) and bfi < C.BFI_PROTEIN_DOMINANT:
        return "same_peak_protein_first"
    return "same_peak_transcription_first"

def classify_relaxed(pph4_rna, pph4_prot, b_rna, b_prot, mr_rna, mr_prot,
                     bfi, mr_rna_fdr=np.nan, mr_prot_fdr=np.nan) -> str:

    rna_signal = (pph4_rna >= C.COLOC_PPH4) or (
        np.isfinite(mr_rna_fdr) and mr_rna_fdr < C.FDR)
    prot_coloc = np.isfinite(pph4_prot) and pph4_prot >= C.COLOC_PPH4
    prot_signal = prot_coloc or (np.isfinite(mr_prot_fdr)
                                 and mr_prot_fdr < C.FDR)
    if np.isfinite(b_rna) and np.isfinite(b_prot) and \
            np.sign(b_rna) != np.sign(b_prot) and min(abs(b_rna), abs(b_prot)) > 0:
        return "opposite"
    if rna_signal and not prot_signal and np.isfinite(bfi) \
            and bfi > C.BFI_BUFFERED:
        return "buffered"
    if prot_coloc and np.isfinite(bfi) and bfi < C.BFI_PROTEIN_DOMINANT:
        return "protein-first"
    if rna_signal and not prot_coloc:
        return "transcription"
    if prot_coloc:
        return "protein-first"
    return "unclassified"

def main() -> int:
    COHORT = sys.argv[1] if len(sys.argv) > 1 else "HERMES"
    eq = IO.read_table(C.work("qtl", f"coloc_eqtl_{COHORT}.tsv"))
    mr_e = IO.read_table(C.work("mr", f"mr_eqtl_{COHORT}.tsv"))
    pq_path = C.work("qtl", f"coloc_pqtl_{COHORT}.tsv")
    mr_p_path = C.work("mr", f"mr_pqtl_{COHORT}.tsv")
    man_e = C.work("qtl", f"coloc_eqtl_manifest_{COHORT}.tsv")
    man_p = C.work("qtl", f"coloc_pqtl_manifest_{COHORT}.tsv")
    IO.require(pq_path, mr_p_path, man_e, man_p)

    eq = eq[eq["status"] == "ok"].copy()
    if eq.empty:
        raise RuntimeError("No successful eQTL colocalisation rows are available")
    if mr_e.empty:
        raise RuntimeError("The eQTL MR table is empty")
    mre = mr_e.rename(columns={"beta": "mr_rna", "p": "mr_rna_p",
                               "FDR": "mr_rna_FDR",
                               "steiger_correct": "mr_rna_steiger"})
    base = eq.merge(mre[["pair_id", "mr_rna", "mr_rna_p",
                         "mr_rna_FDR", "mr_rna_steiger", "n_instruments",
                         "F_mean"]],
                    on="pair_id", how="left")
    base = base.rename(columns={"PP.H4": "PP.H4_eQTL",
                                "PP.H3": "PP.H3_eQTL"})

    if os.path.exists(pq_path):
        pq = IO.read_table(pq_path)
        if pq.empty:
            raise RuntimeError("The pQTL colocalisation table is empty")
        pq = (pq.sort_values("PP.H4", ascending=False)
                .drop_duplicates(subset=["locus_id", "feature"]))
        base = base.merge(
            pq[["locus_id", "feature", "PP.H4", "PP.H3", "top_snp", "beta2",
                "nsnps"]].rename(columns={
                    "PP.H4": "pqtl_PPH4", "PP.H3": "pqtl_PPH3",
                    "top_snp": "pqtl_top_snp", "beta2": "pqtl_beta"}),
            on=["locus_id", "feature"], how="left")
    if os.path.exists(mr_p_path):
        mrp = IO.read_table(mr_p_path)
        if mrp.empty:
            raise RuntimeError("The pQTL MR table is empty")
        mrp = (mrp.sort_values("p")
                  .drop_duplicates(subset=["locus_id", "feature"]))
        base = base.merge(
            mrp[["locus_id", "feature", "beta", "p", "FDR"]].rename(
                columns={"beta": "mr_prot", "p": "mr_prot_p",
                         "FDR": "mr_prot_FDR"}),
            on=["locus_id", "feature"], how="left")

    for col, default in (("pqtl_PPH4", np.nan), ("pqtl_PPH3", np.nan),
                         ("mr_prot", np.nan), ("mr_prot_p", np.nan),
                         ("pqtl_beta", np.nan), ("mr_rna", np.nan),
                         ("mr_rna_p", np.nan), ("pqtl_top_snp", "")):
        if col not in base:
            base[col] = default
    if "mr_prot_FDR" not in base:
        base["mr_prot_FDR"] = np.nan
    if "mr_rna_FDR" not in base:
        base["mr_rna_FDR"] = np.nan
    base["pqtl_PPH4"] = pd.to_numeric(base["pqtl_PPH4"], errors="coerce")
    base["pqtl_beta"] = pd.to_numeric(base["pqtl_beta"], errors="coerce")

    cv = {}
    if os.path.exists(man_e) and os.path.exists(man_p):
        em = IO.read_table(man_e)
        pm = IO.read_table(man_p)
        e_by = {(r.locus_id, r.feature): r.file for r in em.itertuples()}
        p_by = {(r.locus_id, r.feature): r.file for r in pm.itertuples()}
        for key in set(e_by) & set(p_by):
            try:
                e = IO.read_table(e_by[key],
                                  usecols=["_pos", "beta2", "se2"])
                p = IO.read_table(p_by[key],
                                  usecols=["_pos", "beta2", "se2"])
            except Exception:
                continue
            j = e.merge(p, on="_pos", suffixes=("_r", "_p"))
            j = j[(j["se2_r"] > 0) & (j["se2_p"] > 0)]
            if len(j) < 50:
                continue
            zr = (j["beta2_r"] / j["se2_r"]).abs().to_numpy()
            zp = (j["beta2_p"] / j["se2_p"]).abs().to_numpy()
            i_joint = int(np.argmax(zr ** 2 + zp ** 2))
            i_rna = int(np.argmax(zr))
            i_prot = int(np.argmax(zp))
            a = j.iloc[i_joint]
            cv[key] = {
                "beta_rna_joint": float(a["beta2_r"]),
                "beta_prot_joint": float(a["beta2_p"]),
                "z_rna_joint": float(zr[i_joint]),
                "z_prot_joint": float(zp[i_joint]),
                "peak_dist_bp": int(abs(j["_pos"].iloc[i_rna]
                                        - j["_pos"].iloc[i_prot])),
                "dual_z": float(np.max(np.minimum(zr, zp))),
                "ratio_joint": (abs(float(a["beta2_p"]))
                                / abs(float(a["beta2_r"]))
                                if a["beta2_r"] != 0 else np.nan),
            }
    print(f"common-variant layer pairs: {len(cv)}")

    rows = []
    for _, r in base.iterrows():
        b_rna = float(r["beta2"])
        b_prot = float(r["pqtl_beta"]) if np.isfinite(r["pqtl_beta"]) else np.nan
        key = (r["locus_id"], r["feature"])
        info = cv.get(key, {})
        same_snp = key in cv
        if same_snp:
            b_rna = info["beta_rna_joint"]
            b_prot = info["beta_prot_joint"]
        b_tot = float(r["beta1"])
        bfi = 1 - abs(b_prot) / abs(b_rna) if (np.isfinite(b_prot)
                                               and b_rna != 0) else np.nan
        cls = classify(float(r["PP.H4_eQTL"]), float(r["pqtl_PPH4"]), b_rna,
                       b_prot,
                       float(r["mr_rna"]), float(r["mr_prot"]), bfi,
                       float(r["mr_rna_FDR"]) if np.isfinite(r["mr_rna_FDR"])
                       else np.nan,
                       float(r["mr_prot_FDR"]) if np.isfinite(r["mr_prot_FDR"])
                       else np.nan)
        cls_rel = classify_relaxed(
            float(r["PP.H4_eQTL"]), float(r["pqtl_PPH4"]), b_rna, b_prot,
            float(r["mr_rna"]), float(r["mr_prot"]), bfi,
            float(r["mr_rna_FDR"]) if np.isfinite(r["mr_rna_FDR"]) else np.nan,
            float(r["mr_prot_FDR"]) if np.isfinite(r["mr_prot_FDR"]) else np.nan)
        cls_peak = classify_at_shared_peak(
            info.get("peak_dist_bp", np.nan), info.get("dual_z", np.nan),
            b_rna, b_prot, bfi)
        rows.append({
            "locus_id": r["locus_id"], "index_rsid": r["index_rsid"],
            "gene": r["feature"], "tissue": r["tissue"],
            "PP.H4_eQTL": float(r["PP.H4_eQTL"]),
            "PP.H3_eQTL": float(r["PP.H3_eQTL"]),
            "PP.H4_pQTL": float(r["pqtl_PPH4"]) if np.isfinite(r["pqtl_PPH4"])
            else np.nan,
            "PP.H3_pQTL": float(r["pqtl_PPH3"]) if np.isfinite(r["pqtl_PPH3"])
            else np.nan,
            "beta_RNA": b_rna, "beta_protein": b_prot, "beta_total": b_tot,
            "beta_same_variant": same_snp,
            **info,
            "BFI": bfi,
            "MR_RNA_beta": r["mr_rna"], "MR_RNA_p": r["mr_rna_p"],
            "MR_RNA_FDR": r.get("mr_rna_FDR"),
            "n_instruments": r.get("n_instruments"),
            "F_mean": r.get("F_mean"),
            "MR_protein_beta": r["mr_prot"], "MR_protein_p": r["mr_prot_p"],
            "eQTL_top_snp": r.get("top_snp"),
            "pQTL_top_snp": r["pqtl_top_snp"],
            "class": cls,
            "class_relaxed": cls_rel,
            "class_shared_peak": cls_peak,
            "peak_dist_kb": (float(info["peak_dist_bp"]) / 1000
                             if np.isfinite(info.get("peak_dist_bp", np.nan))
                             else np.nan),
            "dual_z": info.get("dual_z", np.nan),
        })
    out = pd.DataFrame(rows)

    order = out.copy()
    order["_p"] = pd.to_numeric(order["PP.H4_pQTL"], errors="coerce").fillna(0)
    order["_r"] = pd.to_numeric(order["PP.H4_eQTL"], errors="coerce").fillna(0)
    order["_rank1"] = -(order["_p"] >= C.COLOC_PPH4).astype(int)
    order["_rank2"] = -(order["_r"] >= C.COLOC_PPH4).astype(int)
    order["_rank3"] = order["MR_RNA_FDR"].fillna(1)
    order["_rank4"] = -order["_r"]
    order = order.sort_values(["_rank1", "_rank2", "_rank3", "_rank4"])
    best = (order.groupby("locus_id", as_index=False).first()
            .drop(columns=[c for c in ("_p", "_r", "_rank1", "_rank2",
                                       "_rank3", "_rank4")
                           if c in order.columns]))
    IO.write_table(out, C.work("mediation", f"layer_attribution_per_gene_{COHORT}.tsv"))
    IO.write_table(best, C.out(f"locus_layer_attribution_{COHORT}.tsv"))
    IO.write_table(out, C.out(f"S2_locus_layers_{COHORT}.tsv"))
    print(best["class"].value_counts(dropna=False).to_string())
    print(f"loci with a matched RNA+protein chain: "
          f"{int(out['beta_protein'].notna().sum())} / {len(out)} gene-locus rows")
    print("BFI>0.5:", int((out["BFI"] > 0.5).sum()), "of",
          int(out["BFI"].notna().sum()))
    return 0

if __name__ == "__main__":
    with IO.step_log("step08_layer_classification"):
        raise SystemExit(main())

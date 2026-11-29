from __future__ import annotations

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "common"))

import hf_config as C
import hf_io as IO

SRC = os.path.join(C.DATA, "ref", "gwascat_download_studies.txt")

PQTL_PMIDS = {
    "39528825": "Western 2024 Nat Genet (plasma proteome, 7008 proteins)",
    "39789286": "Loya 2025 Nat Genet (UKB-PPP Olink, 2923 proteins; trait=gene symbol)",
    "42054495": "Western 2026 Sci Transl Med (CSF proteome, 5329 proteins)",
    "36168886": "Thareja 2022 (QGP, SomaScan, 1301 proteins)",
    "33713611": "Pietzner 2021 (SCALLOP SomaScan, 4979 proteins)",
    "34857953": "Ferkingstad 2021 (deCODE SomaScan, 4907 proteins)",
    "37563310": "Eldjarn 2023 (deCODE Olink, 4719 proteins)",
    "37794186": "Sun 2023 (UKB-PPP Olink, 2941 proteins)",
}

def main() -> int:
    if not os.path.exists(SRC):
        raise FileNotFoundError(SRC)
    df = pd.read_csv(SRC, sep="\t", dtype=str, low_memory=False,
                     on_bad_lines="skip")
    df.columns = [c.strip() for c in df.columns]
    full = df["FULL SUMMARY STATISTICS"].fillna("").str.strip().str.lower()
    has_full = full.isin(["y", "yes", "true"])
    print("studies with full summary statistics:", has_full.sum(), "of", len(df))

    trait = df["DISEASE/TRAIT"].fillna("")
    is_level = trait.str.strip().str.lower().str.endswith("levels")
    avail = df[has_full & is_level].copy()
    print("protein-level traits with full summary statistics:", len(avail))

    print("\nby publication:")
    byp = (avail.groupby(["PUBMED ID", "FIRST AUTHOR", "JOURNAL", "DATE"])
           .size().sort_values(ascending=False).head(25))
    for (pmid, author, journal, date), n in byp.items():
        tag = PQTL_PMIDS.get(str(pmid), "")
        print(f"  PMID {pmid:>9s} {author:>14s} {str(journal)[:22]:<24s} "
              f"{str(date)[:10]}  n={n:<5d} {tag}")

    keep = avail[avail["PUBMED ID"].astype(str).isin(PQTL_PMIDS)].copy()
    print("\nselected pQTL screens:", len(keep))
    out = keep[["STUDY ACCESSION", "DISEASE/TRAIT", "PUBMED ID", "FIRST AUTHOR",
                "JOURNAL", "DATE", "INITIAL SAMPLE SIZE", "COHORT",
                "SUMMARY STATS LOCATION"]].rename(
        columns={"STUDY ACCESSION": "accession", "DISEASE/TRAIT": "trait",
                 "PUBMED ID": "pmid", "FIRST AUTHOR": "first_author",
                 "JOURNAL": "journal", "DATE": "date",
                 "INITIAL SAMPLE SIZE": "sample_size", "COHORT": "cohort",
                 "SUMMARY STATS LOCATION": "ftp_location"})
    out["screen"] = out["pmid"].map(PQTL_PMIDS)

    out["analyte"] = out["trait"].str.replace(
        r"\s+levels\s*$", "", regex=True, case=False).str.strip()
    out["analyte_key"] = out["analyte"].str.lower().str.replace(
        r"[^a-z0-9]+", " ", regex=True).str.strip()
    IO.write_table(out, C.work("qtl", "pqtl_study_inventory.tsv"))
    print("wrote", C.work("qtl", "pqtl_study_inventory.tsv"))
    print(out["analyte"].head(10).to_string(index=False))
    return 0

if __name__ == "__main__":
    with IO.step_log("step06a_pqtl_inventory"):
        raise SystemExit(main())

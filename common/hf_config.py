from __future__ import annotations

import json
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("HF_DATA_DIR", os.path.join(ROOT, "data"))
WORK = os.environ.get("HF_WORK_DIR", os.path.join(ROOT, "work"))
RESULTS = os.environ.get("HF_RESULTS_DIR", os.path.join(ROOT, "results"))
LOGS = os.environ.get("HF_LOGS_DIR", os.path.join(ROOT, "logs"))
SCRIPTS = ROOT

for _d in (DATA, WORK, RESULTS, LOGS):
    os.makedirs(_d, exist_ok=True)

SEED = 20260926
PROJECT_DATE = "2026-09-26"

GWAS_P = 5e-8
GWAS_P_SUGGESTIVE = 1e-5
MAF_MIN = 0.01
INFO_MIN = 0.8
PALINDROME_EAF = (0.45, 0.55)
MHC = ("6", 25_000_000, 35_000_000)
CLUMP_R2 = 0.01
CLUMP_KB = 1000
LOCUS_FLANK = 500_000
SUSIE_L = 10
SUSIE_COV = 0.95
COLOC_PPH4 = 0.8
COLOC_PRIOR = dict(p1=1e-4, p2=1e-4, p12=1e-5)
MR_P = 5e-8
MR_F_MIN = 10.0
FDR = 0.05
N_BOOT = 1000
POWER_Z_MIN = 4.0
SHARED_DIST_KB = 50.0

BFI_BUFFERED = 0.5
BFI_PROTEIN_DOMINANT = 0.3

GWAS = {
    "FinnGen": os.path.join(DATA, "gwas", "finngen_R12_I9_HEARTFAIL.gz"),
    "BBJ_HF": os.path.join(DATA, "gwas", "GCST90668009_BBJ_HF.h.tsv.gz"),
    "BBJ_HFrEF": os.path.join(DATA, "gwas", "GCST90668010_BBJ_HFrEF.h.tsv.gz"),
    "BBJ_HFpEF": os.path.join(DATA, "gwas", "GCST90668011_BBJ_HFpEF.h.tsv.gz"),
    "BBJ_HFnonisch": os.path.join(DATA, "gwas", "GCST90668012_BBJ_HFnonisch.h.tsv.gz"),
    "DCM": os.path.join(DATA, "gwas", "GCST90018834_DCM.h.tsv.gz"),
}

EQTL_HEART = {
    "GTEx_Heart_LV": os.path.join(DATA, "qtl", "eQTLcat",
                                  "GTEx_V8_Heart_Left_Ventricle.tsv.gz"),
    "GTEx_Heart_AA": os.path.join(DATA, "qtl", "eQTLcat",
                                  "GTEx_V8_Heart_Atrial_Appendage.tsv.gz"),
}
EQTLGEN = os.path.join(DATA, "qtl", "eQTLGen_cis_full.txt.gz")

GEO = {
    "GSE141910": os.path.join(DATA, "geo", "GSE141910", "GSE141910_RAW.tar"),
    "GSE116250": os.path.join(DATA, "geo", "GSE116250", "GSE116250_rpkm.txt.gz"),
    "GSE145154": os.path.join(DATA, "geo", "GSE145154", "GSE145154_RAW.tar"),
    "GSE290367_RNA": os.path.join(DATA, "geo", "GSE290367",
                                  "GSE290367_integrated_RNA_adata.h5ad.gz"),
    "GSE290367_ATAC": os.path.join(DATA, "geo", "GSE290367",
                                   "GSE290367_integrated_ATAC_adata.h5ad.gz"),
}

REF = {
    "gtf": os.path.join(DATA, "ref", "Homo_sapiens.GRCh38.112.gtf.gz"),
    "chain": os.path.join(DATA, "ref", "hg19ToHg38.over.chain.gz"),
    "kg_panel": os.path.join(DATA, "ref", "1000G_phase3.ALL.panel"),
    "kg_dir": os.path.join(DATA, "ref", "1000G"),
}

def out(*parts: str) -> str:

    return os.path.join(RESULTS, *parts)

def work(*parts: str) -> str:
    return os.path.join(WORK, *parts)

def log(*parts: str) -> str:
    return os.path.join(LOGS, *parts)

def snapshot() -> dict:

    return {
        "seed": SEED, "project_date": PROJECT_DATE,
        "gwas_p": GWAS_P, "maf_min": MAF_MIN, "info_min": INFO_MIN,
        "palindrome_eaf": PALINDROME_EAF, "mhc": MHC,
        "clump_r2": CLUMP_R2, "clump_kb": CLUMP_KB, "locus_flank": LOCUS_FLANK,
        "susie_L": SUSIE_L, "susie_cov": SUSIE_COV,
        "coloc_pph4": COLOC_PPH4, "coloc_prior": COLOC_PRIOR,
        "mr_p": MR_P, "mr_f_min": MR_F_MIN, "fdr": FDR,
        "n_boot": N_BOOT,
        "power_z_min": POWER_Z_MIN, "shared_dist_kb": SHARED_DIST_KB,
        "bfi_buffered": BFI_BUFFERED, "bfi_protein_dominant": BFI_PROTEIN_DOMINANT,
    }

def write_snapshot(path: str | None = None) -> str:
    path = path or log("config_snapshot.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(snapshot(), fh, indent=2, ensure_ascii=False)
    return path

if __name__ == "__main__":
    print(write_snapshot())

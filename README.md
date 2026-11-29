# From Heart-Failure Risk Loci to Candidate Therapeutic Targets: Cross-Omics Layered Screening

This workflow begins with heart-failure GWAS and fine-mapping, connects heart-failure risk loci with heart eQTL, plasma pQTL, single-nucleus transcriptome and chromatin data, and then layers and ranks candidate genes according to complementary evidence dimensions. The starting inputs are public summary statistics and processed expression or chromatin matrices. FASTQ/BAM-level alignment, quantification and raw sequencing data processing are outside the scope of this code package.

## Repository layout

```text
.
|-- common/              Shared I/O, LD, QTL and statistical helper functions
|-- 02_gwas_qc/          GWAS harmonisation, meta-analysis and sensitivity analysis
|-- 03_finemap/          Locus definition and SuSiE-RSS fine-mapping
|-- 04_atac/             Cell-type cCRE assignment
|-- 05_rna/              Single-nucleus transcriptome atlas and bulk validation
|-- 06_qtl/              eQTL and pQTL colocalisation
|-- 07_mr/               cis-Mendelian randomisation
|-- 08_mediation/        Cross-layer metric calculation and quality control
|-- 09_celltype/         Cell-type assignment by evidence layer
|-- 10_validation/       Directional concordance in independent ventricular cohorts
|-- 12_targets/          Open Targets annotation and candidate target prioritisation
|-- requirements.txt
|-- MANIFEST.tsv
`-- README.md
```

## Environment

The final-result environment was Python 3.9.25 and R 4.4.3. Install the Python dependencies with:

```bash
python -m pip install -r requirements.txt
```

The R dependencies are `susieR`, `coloc` and `data.table`:

```bash
Rscript -e "install.packages(c('susieR', 'coloc', 'data.table'))"
```

If `Rscript` is not on `PATH`, specify the executable through the `RSCRIPT` environment variable.

Input and output directories can be configured without modifying the source code:

```bash
export HF_DATA_DIR=./data
export HF_WORK_DIR=./work
export HF_RESULTS_DIR=./results
export HF_LOGS_DIR=./results/run_logs
```

PowerShell equivalent:

```powershell
$env:HF_DATA_DIR = ".\data"
$env:HF_WORK_DIR = ".\work"
$env:HF_RESULTS_DIR = ".\results"
$env:HF_LOGS_DIR = ".\results\run_logs"
```

If these environment variables are not set, the program will create the corresponding directories under this repository. `common/hf_config.py` lists the required file names for all public inputs.

## Input data

The analysis uses the following public summary statistics and processed public datasets:

- HERMES heart-failure GWAS, GWAS Catalog `GCST009541`
- FinnGen R12 endpoint `I9_HEARTFAIL`
- BioBank Japan heart-failure GWAS, `GCST90668009` to `GCST90668012`
- multi-ancestry DCM GWAS, `GCST90018834`
- 1000 Genomes phase 3 reference genotypes
- GTEx v8 heart eQTL, including left ventricle and atrial appendage
- eQTLGen whole-blood eQTL for tissue-specific control
- UKB-PPP and QGP plasma pQTL summary statistics
- GSE290367 snRNA-seq and snATAC-seq
- GSE141910, GSE116250 and GSE145154 ventricular transcriptomes
- Ensembl GRCh38 release 112 and UCSC lift-over resources
- Open Targets Platform, ClinGen and OMIM annotations

The expected relative directory layout is:

```text
data/
|-- gwas/
|   |-- HERMES_raw_Shah.tsv.gz
|   |-- finngen_R12_I9_HEARTFAIL.gz
|   |-- GCST90668009_BBJ_HF.h.tsv.gz
|   |-- GCST90668010_BBJ_HFrEF.h.tsv.gz
|   |-- GCST90668011_BBJ_HFpEF.h.tsv.gz
|   |-- GCST90668012_BBJ_HFnonisch.h.tsv.gz
|   `-- GCST90018834_DCM.h.tsv.gz
|-- geo/
|   |-- GSE141910/GSE141910_RAW.tar
|   |-- GSE141910/GSE141910_series_matrix.txt.gz
|   |-- GSE116250/GSE116250_rpkm.txt.gz
|   |-- GSE145154/GSE145154_RAW.tar
|   `-- GSE290367/GSE290367_integrated_{RNA,ATAC}_adata.h5ad.gz
|-- qtl/
|   |-- eQTLcat/
|   |   |-- GTEx_V8_Heart_Left_Ventricle.tsv.gz
|   |   |-- GTEx_V8_Heart_Left_Ventricle.tsv.gz.tbi
|   |   |-- GTEx_V8_Heart_Atrial_Appendage.tsv.gz
|   |   `-- GTEx_V8_Heart_Atrial_Appendage.tsv.gz.tbi
|   `-- eQTLGen_cis_full.txt.gz
`-- ref/
    |-- Homo_sapiens.GRCh38.112.gtf.gz
    |-- hg19ToHg38.over.chain.gz
    |-- 1000G_phase3.ALL.panel
    |-- 1000G/
    |-- gwascat_download_studies.txt
    `-- uniprot_human_genes.tsv   (downloaded automatically if absent)
```

## Execution order

Nuclei with a maximum marker score of zero are labelled `unassigned`. They
contribute to neither the numerator nor the denominator of any cell-type
accessibility fraction; the overall composition still uses all nuclei as its
denominator.

```bash
python 02_gwas_qc/01_harmonise_qc.py
python 02_gwas_qc/02_meta_hermes_finngen.py
python 02_gwas_qc/03_meta_sensitivity.py META_HERMES_FinnGen
python 02_gwas_qc/04_lambda_gc_sensitivity.py META_HERMES_FinnGen

python 03_finemap/01_select_loci.py META_HERMES_FinnGen
python 03_finemap/02_susie_prepare.py META_HERMES_FinnGen
Rscript 03_finemap/03_susie_run.R work/finemap/susie_input_META_HERMES_FinnGen work/finemap/susie_out_META_HERMES_FinnGen
Rscript 03_finemap/04_susie_diagnostics.R work/finemap/susie_input_META_HERMES_FinnGen META_HERMES_FinnGen

python 05_rna/01_snrna_atlas.py
python 05_rna/03_atlas_annotate.py
python 04_atac/01_celltype_ccre.py
python 04_atac/02_variant_ccre_overlap.py META_HERMES_FinnGen
python 05_rna/02_bulk_validation.py

python 06_qtl/00_pqtl_inventory.py
python 06_qtl/01_coloc_eqtl.py META_HERMES_FinnGen
Rscript 06_qtl/02_coloc_run.R work/qtl/coloc_input_META_HERMES_FinnGen work/qtl/coloc_eqtl_manifest_META_HERMES_FinnGen.tsv work/qtl/coloc_eqtl_META_HERMES_FinnGen.tsv

python 06_qtl/03_pqtl_match.py META_HERMES_FinnGen
Rscript 06_qtl/02_coloc_run.R work/qtl/coloc_input_META_HERMES_FinnGen work/qtl/coloc_pqtl_manifest_META_HERMES_FinnGen.tsv work/qtl/coloc_pqtl_META_HERMES_FinnGen.tsv
python 06_qtl/04_tissue_specificity.py META_HERMES_FinnGen

python 07_mr/01_mr.py eqtl META_HERMES_FinnGen
python 07_mr/01_mr.py pqtl META_HERMES_FinnGen

python 08_mediation/01_layer_classification.py META_HERMES_FinnGen
python 08_mediation/05_power_conditioned_peaks.py META_HERMES_FinnGen

python 08_mediation/00_common_variant_buffering.py META_HERMES_FinnGen
python 08_mediation/09_anchor_bias.py META_HERMES_FinnGen
python 08_mediation/07_power_ci.py META_HERMES_FinnGen

python 09_celltype/01_assignment.py META_HERMES_FinnGen
python 10_validation/01_concordance.py META_HERMES_FinnGen

python 12_targets/01_opentargets.py
python 12_targets/02_final_targets.py META_HERMES_FinnGen
python 12_targets/03_target_shortlist.py META_HERMES_FinnGen
```

## Main outputs

- GWAS quality-control summaries and harmonised parquet files: `work/gwas/`
- Fine-mapping inputs, credible sets and diagnostic results: `work/finemap/`
- QTL colocalisation, cis-MR and cross-layer records: `work/` and `results/`
- Final evidence layers, target annotations, candidate shortlists and summary tables: `results/`

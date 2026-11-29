from __future__ import annotations

import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "common"))

import hf_config as C
import hf_genes as GN
import hf_io as IO
import hf_liftover as LV
import hf_qtl as Q

UNIPROT_TSV = os.path.join(C.DATA, "ref", "uniprot_human_genes.tsv")
UNIPROT_URL = ("https://rest.uniprot.org/uniprotkb/stream?query="
               "organism_id%3A9606%20AND%20reviewed%3Atrue"
               "&format=tsv&fields=accession,gene_primary,protein_name,"
               "gene_names")
COHORT = sys.argv[1] if len(sys.argv) > 1 else "HERMES"
OUT = C.work("qtl", f"coloc_input_{COHORT}")

def norm_name(s: str) -> str:
    s = re.sub(r"\s*\(analyte[^)]*\)", "", str(s))
    s = re.sub(r"^(cerebrospinal fluid|plasma|serum)\s+protein\s+", "", s,
               flags=re.I)
    s = re.sub(r"\s+protein\s*$", "", s, flags=re.I)
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()

def uniprot_map() -> pd.DataFrame:
    if not os.path.exists(UNIPROT_TSV):
        import urllib.request
        print("fetching UniProt human reference ...")
        req = urllib.request.Request(UNIPROT_URL, headers={"User-Agent": "hf-multiomics"})
        data = urllib.request.urlopen(req, timeout=300).read()
        with open(UNIPROT_TSV, "wb") as fh:
            fh.write(data)
    df = pd.read_csv(UNIPROT_TSV, sep="\t")
    df.columns = ["accession", "gene", "protein_name", "gene_names"][:len(df.columns)]
    df = df.dropna(subset=["gene"])
    df["key"] = df["protein_name"].map(norm_name)
    return df

def main() -> int:
    inv = IO.read_table(C.work("qtl", "pqtl_study_inventory.tsv"))

    KEEP = {"39789286", "36168886"}
    inv = inv[inv["pmid"].astype(str).isin(KEEP)].copy()
    inv["symbol"] = ""

    m_loya = inv["pmid"].astype(str) == "39789286"
    inv.loc[m_loya, "symbol"] = (
        inv.loc[m_loya, "analyte"].astype(str)
        .str.replace(r"\s*protein\s*$", "", regex=True, case=False).str.strip())

    up = uniprot_map()
    up_exact = dict(zip(up["key"], up["gene"]))
    inv.loc[~m_loya, "symbol"] = inv.loc[~m_loya, "analyte"].map(norm_name).map(up_exact)
    inv["symbol"] = inv["symbol"].fillna("")

    sym2gene = {}
    for _, r in up.iterrows():
        sym2gene.setdefault(str(r["gene"]).upper(), r["accession"])
    inv["uniprot"] = inv["symbol"].str.upper().map(sym2gene)
    matched = inv[inv["symbol"] != ""]
    print(f"analytes mapped to a gene symbol: {len(matched)}/{len(inv)}")
    print(matched.groupby(inv["pmid"].astype(str)).size().to_string())
    IO.write_table(inv, C.work("qtl", "pqtl_analyte_gene_map.tsv"))

    loci = IO.read_table(C.work("finemap", f"loci_{COHORT}.tsv"))
    genes = GN.load()
    chain = LV.load()
    gwas = IO.read_table(C.work("gwas", f"{COHORT}.qc.parquet"))
    gwas["CHR"] = gwas["CHR"].astype(str)

    by_sym = {}
    for _, r in matched.iterrows():
        by_sym.setdefault(str(r["symbol"]).upper(), []).append(r)

    os.makedirs(OUT, exist_ok=True)
    manifest, coverage = [], []
    for _, loc in loci.iterrows():
        chrom = str(loc["CHR"])
        start, end = int(loc["start"]), int(loc["end"])
        g = gwas[(gwas["CHR"] == chrom) & gwas["BP"].between(start, end)].copy()
        if len(g) < 50:
            continue
        g38 = []
        for _, r in g.iterrows():
            hit = chain.lift(chrom, int(r["BP"]) - 1)
            if hit and hit[0] == chrom:
                g38.append((int(hit[1]) + 1, int(r["BP"]), r["EA"], r["OA"],
                            r["BETA"], r["SE"], r["EAF"]))
        if len(g38) < 50:
            continue
        gg = pd.DataFrame(g38, columns=["BP", "BP19", "EA", "OA", "BETA",
                                        "SE", "EAF"])
        gg["CHR"] = chrom
        s38, e38 = int(gg["BP"].min() - 1), int(gg["BP"].max() + 1)
        win_genes = GN.in_window(genes, chrom, s38, e38)
        coverage.append({"locus_id": loc["locus_id"], "n_genes_in_window":
                         len(win_genes),
                         "n_protein_coding": int((win_genes["biotype"]
                                                  == "protein_coding").sum())})
        for _, gene in win_genes.iterrows():
            sym = str(gene["symbol"]).upper()
            if sym not in by_sym:
                continue
            for entry in by_sym[sym]:
                acc = entry["accession"]
                url = (str(entry["ftp_location"]).replace("http://", "https://")
                       + f"/harmonised/{acc}.h.tsv.gz")
                try:
                    q = Q.read_gwascat_pqtl(url, chrom, s38, e38, gene["gene_id"])
                except Exception as exc:
                    print(f"    {acc} {sym}: {type(exc).__name__} {exc}")
                    continue
                if q.empty:
                    continue
                h = Q.harmonise(gg, q)
                if len(h) < 50:
                    continue
                tag = (f"{loc['locus_id']}__PQTL{entry['pmid']}__"
                       f"{gene['gene_id']}")
                h2 = h.assign(beta1=h["BETA"], se1=h["SE"])
                path = Q.write_coloc_input(h2, os.path.join(OUT, tag + ".tsv"))
                manifest.append({
                    "pair_id": tag, "locus_id": loc["locus_id"],
                    "tissue": f"pQTL_{entry['pmid']}", "feature": gene["gene_id"],
                    "symbol": sym, "kind": "pqtl", "accession": acc,
                    "analyte": entry["analyte"], "index_rsid": loc["index_rsid"],
                    "CHR": chrom, "n_snps": len(h), "file": path})
                print(f"    {loc['locus_id']} {sym} ({acc}): {len(h)} SNPs")

    man = pd.DataFrame(manifest)
    IO.write_table(man, C.work("qtl", f"coloc_pqtl_manifest_{COHORT}.tsv"))
    IO.write_table(pd.DataFrame(coverage), C.work("qtl", "locus_gene_coverage.tsv"))
    print(f"pQTL coloc inputs: {len(man)}")
    if man.empty:
        raise RuntimeError(
            "No pQTL colocalisation inputs were generated. Check the pQTL "
            "inventory, analyte mapping, and harmonised variant files."
        )
    return 0

if __name__ == "__main__":
    with IO.step_log("step06a_pqtl_match"):
        raise SystemExit(main())

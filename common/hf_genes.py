from __future__ import annotations

import gzip
import os
import re

import pandas as pd

import hf_config as C

GENE_TSV = os.path.join(C.WORK, "ref", "genes_GRCh38.tsv")

KEEP_BIOTYPES = {"protein_coding", "lncRNA"}

def build(gtf: str | None = None, out: str | None = None,
          force: bool = False) -> pd.DataFrame:
    gtf = gtf or C.REF["gtf"]
    out = out or GENE_TSV
    if os.path.exists(out) and not force:
        return pd.read_csv(out, sep="\t")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    rows = []
    with gzip.open(gtf, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.split("\t")
            if len(f) < 9 or f[2] != "gene":
                continue
            attr = f[8]
            gid = re.search(r'gene_id "([^"]+)"', attr)
            gname = re.search(r'gene_name "([^"]+)"', attr)
            btype = re.search(r'gene_biotype "([^"]+)"', attr)
            if not gid:
                continue
            bt = btype.group(1) if btype else ""
            if bt not in KEEP_BIOTYPES:
                continue
            rows.append((gid.group(1).split(".")[0],
                         gname.group(1) if gname else "",
                         f[0].replace("chr", ""), int(f[3]), int(f[4]),
                         f[6], bt))
    df = pd.DataFrame(rows, columns=["gene_id", "symbol", "chr", "start",
                                     "end", "strand", "biotype"])
    df.to_csv(out, sep="\t", index=False)
    return df

def load(force: bool = False) -> pd.DataFrame:
    return build(force=force)

def in_window(df: pd.DataFrame, chrom: str, start: int, end: int,
              pad: int = 0) -> pd.DataFrame:
    c = str(chrom).replace("chr", "")
    sub = df[(df["chr"] == c)]
    sub = sub[(sub["start"] <= end + pad) & (sub["end"] >= start - pad)]
    return sub.reset_index(drop=True)

def nearest(df: pd.DataFrame, chrom: str, pos: int, k: int = 5) -> pd.DataFrame:
    c = str(chrom).replace("chr", "")
    sub = df[df["chr"] == c].copy()
    if sub.empty:
        return sub
    mid = (sub["start"] + sub["end"]) / 2
    sub["distance"] = (mid - pos).abs()
    return sub.nsmallest(k, "distance")

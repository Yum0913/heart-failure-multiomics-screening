from __future__ import annotations

import gzip
import os
import shutil
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "common"))

import hf_config as C
import hf_genes as GN
import hf_h5ad as H
import hf_io as IO
import hf_liftover as LV

MIN_FRAC = 0.05
CHUNK = 1024
PROMOTER = 2000
LOCUS_FLANK = 500_000

MARKERS = {
    "cardiomyocyte": ["TTN", "MYH7", "TNNT2", "MYBPC3", "NPPA", "MYL2",
                      "TNNI3", "RYR2", "ACTC1", "PLN"],
    "fibroblast": ["DCN", "COL1A1", "COL3A1", "POSTN", "LUM", "FBLN1",
                   "COL1A2", "PDGFRA"],
    "endothelial": ["PECAM1", "VWF", "CDH5", "EGFL7", "AQP1", "CLDN5"],
    "myeloid": ["CD163", "LYZ", "CD68", "CSF1R", "ITGAM", "AIF1", "C1QA"],
    "lymphoid": ["CD3E", "IL7R", "CD2", "SKAP1", "CD8A", "NKG7", "MS4A1"],
    "pericyte": ["ABCC9", "RGS5", "PDGFRB", "NOTCH3", "KCNJ8"],
    "adipocyte": ["ADIPOQ", "PLIN1", "GPAM", "LEP", "CIDEC"],
    "neural_glial": ["PLP1", "NRXN1", "SOX10", "S100B", "MPZ"],
    "mesothelial": ["MSLN", "UPK3B", "WT1", "BNC1"],
}

def ensure_h5ad(gz: str):
    if not os.path.exists(gz):
        return None
    out = gz[:-3] if gz.endswith(".gz") else gz
    if os.path.exists(out) and os.path.getsize(out) > (1 << 30) and \
            not os.path.exists(out + ".corrupt"):
        return out
    free = shutil.disk_usage(os.path.dirname(out)).free
    if free < os.path.getsize(gz) * 5:
        print(f"  insufficient disk to decompress {os.path.basename(gz)}")
        return None
    print(f"  decompressing {os.path.basename(gz)} (this takes ~10-20 min)")
    with gzip.open(gz, "rb") as src, open(out, "wb") as dst:
        shutil.copyfileobj(src, dst, 1 << 22)
    return out

def main() -> int:
    path = ensure_h5ad(C.GEO["GSE290367_ATAC"])
    if path is None:
        raise FileNotFoundError(
            "ATAC h5ad source is missing or could not be decompressed: "
            + C.GEO["GSE290367_ATAC"]
        )
    os.makedirs(C.work("atac"), exist_ok=True)
    a = H.H5AD(path)
    print(f"snATAC: {a.shape[0]:,} nuclei x {a.shape[1]:,} peaks "
          f"(X={a.X.encoding})")

    m = pd.Series([str(v) for v in a.var_names]).str.extract(
        r"^(chr)?([0-9XYM]+)[:\-_](\d+)[\-_](\d+)")
    chrom_v = m[1].to_numpy()
    start_v = pd.to_numeric(m[2], errors="coerce").to_numpy()
    end_v = pd.to_numeric(m[3], errors="coerce").to_numpy()
    ok = np.isfinite(start_v) & np.isfinite(end_v)
    print(f"peaks with parseable coordinates: {ok.sum():,} / {a.shape[1]:,}")

    genes = GN.load()

    marker_cols, marker_names, marker_sets = [], [], {}
    for ct, syms in MARKERS.items():
        cols = []
        for s in syms:
            g = genes[genes["symbol"] == s]
            for r in g.itertuples():
                tss = r.start if r.strand == "+" else r.end
                sel = (chrom_v == str(r.chr)) & ok & \
                    (start_v < tss + PROMOTER) & (end_v > tss - PROMOTER)
                cols += list(np.where(sel)[0])
        cols = sorted(set(cols))
        marker_sets[ct] = (len(marker_cols), len(cols))
        marker_cols += cols
        marker_names.append(ct)
    if not marker_cols:
        raise RuntimeError(
            "No marker-promoter peaks were found in the ATAC object."
        )
    print("marker promoter peaks:",
          {k: v[1] for k, v in marker_sets.items()})

    loci = IO.read_table(C.work("finemap", "loci_META_HERMES_FinnGen.tsv"))
    chain = LV.load()
    locus_mask = np.zeros(a.shape[1], bool)
    for r in loci.itertuples():
        hit = chain.lift(str(r.CHR), int(r.BP) - 1)
        if not hit or hit[0] != str(r.CHR):
            continue
        p38 = int(hit[1]) + 1
        locus_mask |= (ok & (chrom_v == str(r.CHR)) & ok
                       & (start_v <= p38 + LOCUS_FLANK)
                       & (end_v >= p38 - LOCUS_FLANK))
    locus_cols = np.where(locus_mask)[0]
    if locus_cols.size == 0:
        raise RuntimeError(
            "No ATAC peaks were found within the configured locus windows."
        )
    print(f"locus-proximal peaks (+/-{LOCUS_FLANK//1000} kb of 41 loci): "
          f"{locus_cols.size:,}")

    types = list(MARKERS)
    n_cells_total = a.shape[0]
    marker_matrix = np.zeros((n_cells_total, len(marker_cols)), dtype=np.uint8)
    mk_pos = {c: i for i, c in enumerate(marker_cols)}
    print("reading marker promoter columns ...")
    for c, rows, vals in a.X.columns(marker_cols):
        marker_matrix[rows, mk_pos[c]] = 1
    score = np.zeros((n_cells_total, len(types)), dtype=np.float32)
    for t, ct in enumerate(types):
        i0, n = marker_sets[ct]
        if n:
            score[:, t] = marker_matrix[:, i0:i0 + n].mean(axis=1)
    assigned = score.max(axis=1) > 0
    assign = np.full(n_cells_total, -1, dtype=np.int16)
    assign[assigned] = score[assigned].argmax(axis=1)
    n_cells = np.bincount(
        assign[assigned], minlength=len(types)).astype(np.int64)
    n_unassigned = int((~assigned).sum())
    del marker_matrix, score
    print("cell-type assignment done:",
          {types[i]: int(n_cells[i]) for i in range(len(types))})
    print("unassigned nuclei:", n_unassigned)

    acc = np.zeros((len(types), locus_cols.size), dtype=np.int64)
    lo_pos = {c: i for i, c in enumerate(locus_cols)}
    n_done = 0
    for c, rows, vals in a.X.columns(locus_cols):
        if rows.size == 0:
            n_done += 1
            continue
        valid = assign[rows]
        valid = valid[valid >= 0]
        acc[:, lo_pos[c]] += np.bincount(valid, minlength=len(types))
        n_done += 1
        if n_done % 2000 == 0:
            print(f"   {n_done:,}/{locus_cols.size:,} locus peaks")

    frac = acc / np.maximum(n_cells, 1)[:, None]
    ccre = (frac >= MIN_FRAC).any(axis=0)
    summary = pd.DataFrame({
        "cell_type": types + ["unassigned"],
        "n_nuclei": np.append(n_cells, n_unassigned),
        "pct": 100 * np.append(n_cells, n_unassigned) / n_cells_total,
    })
    IO.write_table(summary, C.work("atac", "atac_celltypes.tsv"))
    print(summary.to_string(index=False))
    bed = pd.DataFrame({"chrom": chrom_v[locus_cols],
                        "start": start_v[locus_cols].astype(int),
                        "end": end_v[locus_cols].astype(int),
                        "mean_frac": frac.mean(axis=0),
                        "best_celltype": [types[i] for i in frac.argmax(axis=0)],
                        "is_ccre": ccre})
    IO.write_table(bed, C.work("atac", "ccre_all_peaks.tsv.gz"))
    bed[bed["is_ccre"]][["chrom", "start", "end"]].to_csv(
        C.work("atac", "ccre.bed"), sep="\t", index=False, header=False)
    fr = pd.DataFrame(frac[:, ccre].T, columns=types)
    fr.insert(0, "peak", np.array([str(v) for v in a.var_names])[locus_cols][ccre])
    IO.write_table(fr, C.work("atac", "celltype_accessibility.tsv.gz"))
    print(f"cCREs at locus peaks: {int(ccre.sum()):,} of {locus_cols.size:,}")
    a.close()
    return 0

if __name__ == "__main__":
    with IO.step_log("step03_atac_ccre"):
        raise SystemExit(main())

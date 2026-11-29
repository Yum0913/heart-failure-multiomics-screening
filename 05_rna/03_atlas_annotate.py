from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "common"))

import hf_config as C
import hf_h5ad as H
import hf_io as IO

MARKERS = {
    "cardiomyocyte": ["TTN", "MYH7", "TNNT2", "MYBPC3", "NPPA", "ACTC1",
                      "TNNI3", "MYL2", "RYR2", "PLN", "MYH6", "DES"],
    "fibroblast": ["DCN", "COL1A1", "COL3A1", "POSTN", "LUM", "FBLN1",
                   "COL1A2", "FN1", "GSN", "PDGFRA"],
    "endothelial": ["PECAM1", "VWF", "CDH5", "EGFL7", "AQP1", "PODXL",
                    "CLDN5", "RAMP2"],
    "myeloid": ["CD163", "LYZ", "CD68", "CSF1R", "ITGAM", "FCGR3A", "AIF1",
                "TYROBP", "C1QA"],
    "lymphoid": ["CD3E", "IL7R", "CD2", "SKAP1", "THEMIS", "CD8A", "CD79A",
                 "MS4A1", "NKG7"],
    "pericyte": ["ABCC9", "RGS5", "PDGFRB", "NOTCH3", "KCNJ8", "CSPG4"],
    "adipocyte": ["ADIPOQ", "PLIN1", "GPAM", "LEP", "CIDEC", "LIPE"],
    "neural_glial": ["PLP1", "NRXN1", "SOX10", "S100B", "MPZ"],
    "mesothelial": ["MSLN", "UPK3B", "WT1", "BNC1"],
}
CLUSTER_COL = "leiden1.0"
CHUNK = 8192

def main() -> int:
    path = os.path.join(C.DATA, "geo", "GSE290367",
                        "GSE290367_integrated_RNA_adata.h5ad")
    if not os.path.exists(path):
        raise FileNotFoundError(
            "Decompressed RNA atlas not found. Run "
            "05_rna/01_snrna_atlas.py first to create: " + path
        )
    os.makedirs(C.work("rna"), exist_ok=True)
    a = H.H5AD(path)
    print(f"atlas {a.shape[0]:,} cells x {a.shape[1]:,} genes, "
          f"X={a.X.encoding}")
    cl = a.obs[CLUSTER_COL].astype(str).to_numpy()
    clusters = sorted(pd.unique(cl))
    cidx = {c: i for i, c in enumerate(clusters)}
    code = np.array([cidx[c] for c in cl], dtype=np.int32)
    n_cells = np.bincount(code, minlength=len(clusters))

    acc = np.zeros((len(clusters), a.shape[1]), dtype=np.float64)
    t0 = time.time()
    for s in range(0, a.shape[0], CHUNK):
        e = min(s + CHUNK, a.shape[0])
        block = a.X.rows(s, e)
        blk_code = code[s:e]
        for k in np.unique(blk_code):
            acc[k] += block[blk_code == k].sum(axis=0)
        if (s // CHUNK) % 40 == 0:
            print(f"   {e:,}/{a.shape[0]:,} cells "
                  f"({time.time() - t0:.0f}s)")
    mean = acc / np.maximum(n_cells, 1)[:, None]
    genes = np.array([str(g) for g in a.var_names])
    cm = pd.DataFrame(mean, columns=genes)
    cm.insert(0, "cluster", clusters)
    IO.write_table(cm, C.work("rna", "cluster_mean_expression.tsv.gz"))

    z = (cm[genes] - cm[genes].mean()) / cm[genes].std().replace(0, np.nan)
    rows = []
    for i, c in enumerate(clusters):
        scores = {}
        for ct, mk in MARKERS.items():
            present = [g for g in mk if g in cm.columns]
            scores[ct] = float(z.iloc[i][present].mean()) if present else -np.inf
        best = max(scores, key=scores.get)
        rows.append({"cluster": c, "n_cells": int(n_cells[i]),
                     "cell_type": best, "score": scores[best],
                     **{f"score_{k}": v for k, v in scores.items()}})
    cl_tab = pd.DataFrame(rows)
    IO.write_table(cl_tab, C.work("rna", "atlas_cluster_markers.tsv"))
    print(cl_tab[["cluster", "n_cells", "cell_type", "score"]].to_string(index=False))

    lab = dict(zip(cl_tab["cluster"], cl_tab["cell_type"]))
    cm["cell_type"] = cm["cluster"].map(lab)
    gm = cm.groupby("cell_type")[genes].mean().T
    frac = gm.div(gm.sum(axis=1), axis=0)
    top = frac.max(axis=1)
    tau = (1 - frac.div(top, axis=0)).sum(axis=1) / max(frac.shape[1] - 1, 1)
    sch = (gm.div(gm.sum(axis=0), axis=1)).max(axis=1) / \
        (gm.div(gm.sum(axis=0), axis=1)).sum(axis=1)
    spec = pd.DataFrame({"gene": gm.index, "top_cell_type": frac.idxmax(axis=1),
                         "Tau": tau.to_numpy(), "Schurmann": sch.to_numpy()})
    IO.write_table(spec, C.work("rna", "celltype_specificity.tsv"))
    IO.write_table(gm.reset_index().rename(columns={"index": "gene"}),
                   C.work("rna", "gene_celltype_matrix.tsv.gz"))
    print("cell-type composition:")
    print(cl_tab.groupby("cell_type")["n_cells"].sum().sort_values(
        ascending=False).to_string())
    print("wrote transcript-layer atlas tables")
    a.close()
    return 0

if __name__ == "__main__":
    with IO.step_log("step04c_atlas_annotate"):
        raise SystemExit(main())

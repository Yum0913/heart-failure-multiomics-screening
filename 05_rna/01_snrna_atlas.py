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
import hf_io as IO

MARKERS = {
    "cardiomyocyte": ["TTN", "MYH7", "TNNT2", "NPPA", "MYBPC3"],
    "fibroblast": ["DCN", "COL1A1", "COL3A1", "POSTN", "LUM"],
    "endothelial": ["PECAM1", "VWF", "CDH5", "EGFL7"],
    "myeloid": ["CD163", "LYZ", "CD68", "CSF1R"],
    "lymphoid": ["CD3E", "IL7R", "CD2", "SKAP1"],
    "pericyte": ["ABCC9", "RGS5", "PDGFRB", "NOTCH3"],
    "adipocyte": ["ADIPOQ", "PLIN1", "GPAM", "LEP"],
}

def ensure_h5ad(gz: str):
    if not os.path.exists(gz):
        return None
    out = gz[:-3] if gz.endswith(".gz") else gz
    if os.path.exists(out) and os.path.getsize(out) > 1 << 30:
        return out
    free = shutil.disk_usage(os.path.dirname(out)).free
    if free < os.path.getsize(gz) * 4:
        print(f"  insufficient disk for {os.path.basename(gz)}")
        return None
    print(f"  decompressing {os.path.basename(gz)}")
    with gzip.open(gz, "rb") as src, open(out, "wb") as dst:
        shutil.copyfileobj(src, dst, 1 << 22)
    return out

def pick(obs, names):
    lower = {c.lower(): c for c in obs.columns}
    for n in names:
        for k, v in lower.items():
            if n in k:
                return v
    return None

def main() -> int:
    import anndata as ad

    path = ensure_h5ad(C.GEO["GSE290367_RNA"])
    if path is None:
        raise FileNotFoundError(
            "RNA h5ad source is missing or could not be decompressed: "
            + C.GEO["GSE290367_RNA"]
        )
    os.makedirs(C.work("rna"), exist_ok=True)
    print("opening backed:", path)
    a = ad.read_h5ad(path, backed="r")
    print("shape", a.shape, "| obs cols:", list(a.obs.columns)[:30])
    print("| obsm keys:", list(getattr(a, "obsm_keys", lambda: [])()))

    ct_col = pick(a.obs, ("cell_type", "celltype", "annotation", "majorclass"))
    donor_col = pick(a.obs, ("donor", "sample", "individual", "orig.ident"))
    cond_col = pick(a.obs, ("condition", "disease", "group", "status", "diagnosis"))
    print(f"cell type: {ct_col} | donor: {donor_col} | condition: {cond_col}")

    obs = a.obs.copy()
    if ct_col is None:
        raise RuntimeError(
            "The RNA atlas has no deposited cell-type annotation. "
            "Run 05_rna/03_atlas_annotate.py after marker-based annotation."
        )
    if donor_col is None:
        donor_col = "donor" if "donor" in obs else obs.columns[0]
    obs["_ct"] = obs[ct_col].astype(str)
    obs["_donor"] = obs[donor_col].astype(str)
    if cond_col:
        obs["_cond"] = obs[cond_col].astype(str)
    else:
        obs["_cond"] = "unknown"

    summary = (obs.groupby("_ct")
               .agg(n_cells=("_ct", "size"), n_donors=("_donor", "nunique"))
               .reset_index().rename(columns={"_ct": "cell_type"}))

    sym = None
    for c in ("gene_symbol", "symbol", "feature_name", "gene_name"):
        if c in a.var.columns:
            sym = a.var[c].astype(str)
            break
    if sym is None:
        sym = pd.Series([v.split(".")[0] for v in a.var_names],
                        index=a.var_names)
    sym2idx = {}
    for i, s in enumerate(sym):
        sym2idx.setdefault(s, i)
    want = {g for gs in MARKERS.values() for g in gs if g in sym2idx}
    if want:
        idx = sorted(sym2idx[g] for g in want)
        expr = a[:, idx].to_memory().X
        import scipy.sparse as sp
        expr = np.asarray(expr.todense()) if sp.issparse(expr) else np.asarray(expr)
        mk = pd.DataFrame(expr, columns=[sym.iloc[i] for i in idx])
        mk["_ct"] = obs["_ct"].to_numpy()
        mean = mk.groupby("_ct").mean(numeric_only=True)
        IO.write_table(mean.reset_index(), C.work("rna", "marker_expression.tsv"))
        print("marker means written for", len(want), "markers")
    IO.write_table(summary, C.work("rna", "atlas_celltypes.tsv"))
    print(summary.to_string(index=False))

    print("building donor x cell-type pseudo-bulk ...")
    import scipy.sparse as sp
    groups = obs.groupby(["_donor", "_ct"]).size()
    keep = groups[groups >= 10]
    print(f"donor x cell-type groups with >=10 cells: {len(keep)}")
    X = a.X
    rows = {}
    idx_by_group = obs.groupby(["_donor", "_ct"]).groups
    n_cells, n_genes = a.shape
    for (dn, ct), ix in idx_by_group.items():
        if (dn, ct) not in keep.index:
            continue
        pos = obs.index.get_indexer(ix)
        sub = X[pos] if not hasattr(X, "toarray") else X[pos]
        rows[(dn, ct)] = np.asarray(sub.sum(axis=0)).ravel()
    if not rows:
        raise RuntimeError(
            "No donor x cell-type groups had at least 10 cells; "
            "pseudo-bulk construction cannot proceed."
        )
    pb = pd.DataFrame(rows, index=a.var_names).T
    pb.index = pd.MultiIndex.from_tuples(pb.index, names=["donor", "cell_type"])
    IO.write_table(pb.reset_index(), C.work("rna", "donor_celltype_pseudobulk.tsv.gz"))

    ct_mean = pb.groupby("cell_type").mean()
    ct_mean = ct_mean.div(ct_mean.sum(axis=1), axis=0)
    frac = ct_mean.div(ct_mean.max(axis=1), axis=0)
    tau = (1 - frac).sum(axis=1) / (ct_mean.shape[1] - 1)
    across = ct_mean.div(ct_mean.sum(axis=0), axis=1)
    schurmann = across.max(axis=1) / across.sum(axis=1)
    spec = pd.DataFrame({"Tau": tau, "Schurmann": schurmann,
                         "top_cell_type": ct_mean.idxmax(axis=1)}).reset_index()
    spec = spec.rename(columns={"index": "gene"})
    IO.write_table(spec, C.work("rna", "celltype_specificity.tsv"))

    gm = ct_mean.reset_index().rename(columns={"index": "gene"})
    IO.write_table(gm, C.work("rna", "gene_celltype_matrix.tsv.gz"))
    print("wrote transcript-layer tables")
    return 0

if __name__ == "__main__":
    with IO.step_log("step04a_snrna_atlas"):
        raise SystemExit(main())

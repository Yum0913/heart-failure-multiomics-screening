from __future__ import annotations

import glob
import gzip
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "common"))

import hf_config as C
import hf_io as IO

OUT = C.work("bulk")

def _lm_de(mat: pd.DataFrame, design: pd.DataFrame, term: str) -> pd.DataFrame:

    X = design.to_numpy(float)
    XtX_inv = np.linalg.pinv(X.T @ X)
    Y = mat.to_numpy(float).T
    beta = XtX_inv @ X.T @ Y
    resid = Y - X @ beta
    dof = X.shape[0] - np.linalg.matrix_rank(X)
    sigma2 = (resid ** 2).sum(0) / max(dof, 1)
    se = np.sqrt(np.outer(np.diag(XtX_inv), sigma2))
    j = list(design.columns).index(term)
    t = beta[j] / np.where(se[j] == 0, np.nan, se[j])
    from scipy import stats as st
    p = 2 * st.t.sf(np.abs(t), dof)
    return pd.DataFrame({"gene": mat.index, "log2FC": beta[j], "se": se[j],
                         "t": t, "p": p})

def parse_series_matrix(path: str) -> pd.DataFrame:

    fields = {}
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.startswith("!Sample_"):
                continue
            parts = line.rstrip("\n").split("\t")
            key = parts[0].lstrip("!")
            vals = [v.strip('"') for v in parts[1:]]
            fields.setdefault(key, []).append(vals)
    title = None
    for k, v in fields.items():
        if k == "Sample_title":
            title = v[0]
    if title is None:
        raise ValueError(f"No sample titles found in {path}")
    df = pd.DataFrame({"sample": title})
    for k, blocks in fields.items():
        if not k.startswith("Sample_characteristics"):
            continue
        for vals in blocks:
            if not vals:
                continue
            first = vals[0]
            if ":" not in first:
                continue
            name = first.split(":", 1)[0].strip().lower()
            parsed = [v.split(":", 1)[1].strip() if ":" in v else "" for v in vals]
            if name not in df.columns:
                df[name] = parsed
    return df

def load_gse141910() -> tuple[pd.DataFrame, pd.DataFrame]:
    files = sorted(glob.glob(os.path.join(C.WORK, "bulk", "GSE141910", "*.csv.gz")))
    if not files:
        raise FileNotFoundError("run `tar -xf` on GSE141910_RAW.tar first")
    cols = {}
    for f in files:
        s = os.path.basename(f).split("_", 1)[1].replace(".csv.gz", "")
        d = pd.read_csv(f, index_col=0)
        if d.shape[1] != 1:
            d = d.iloc[:, [0]]
        cols[s] = d.iloc[:, 0]
    mat = pd.DataFrame(cols)
    mat.index.name = "gene"

    sm = os.path.join(C.DATA, "geo", "GSE141910",
                      "GSE141910_series_matrix.txt.gz")
    if os.path.exists(sm):
        ann = parse_series_matrix(sm)
        ann = ann.rename(columns={"etiology": "etiology"})
        ann["condition"] = np.where(
            ann["etiology"].str.contains("Non-Failing", case=False, na=False),
            "NF", "HF")
        ann["aetiology"] = ann["etiology"].str.extract(
            r"\((.*?)\)", expand=False).fillna("NF")
        ann["aetiology"] = np.where(ann["condition"] == "NF", "NF",
                                    ann["aetiology"])
        ann["sex"] = ann.get("sex", "")
        ann["age"] = pd.to_numeric(ann.get("age"), errors="coerce")
        ann["race"] = ann.get("race", "")
        pheno = ann[["sample", "condition", "aetiology", "sex", "age", "race"]]
        pheno = pheno[pheno["sample"].isin(mat.columns)].reset_index(drop=True)
    else:
        pheno = pd.DataFrame({"sample": mat.columns,
                              "condition": ["HF"] * mat.shape[1],
                              "aetiology": ["NA"] * mat.shape[1]})
    pheno["group"] = pheno["condition"]
    IO.write_table(pheno, os.path.join(OUT, "GSE141910_pheno.tsv"))
    return mat, pheno

def load_gse116250() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(C.GEO["GSE116250"], sep="\t", index_col=0)
    cm = df["Common_name"]
    mat = df.drop(columns=["Common_name"])
    mat.index.name = "gene"
    group = []
    for s in mat.columns:
        if s.startswith("NF"):
            group.append("NF")
        elif s.startswith("DCM"):
            group.append("DCM")
        elif s.startswith("ICM"):
            group.append("ICM")
        else:
            group.append("NA")
    pheno = pd.DataFrame({"sample": mat.columns, "group": group})
    pheno["condition"] = np.where(pheno["group"] == "NF", "NF", "HF")
    gene_symbols = pd.DataFrame({"gene": mat.index, "symbol": cm.to_numpy()})
    IO.write_table(gene_symbols, os.path.join(OUT, "GSE116250_symbols.tsv"))
    return mat, pheno

def load_gse145154_pseudobulk() -> tuple[pd.DataFrame, pd.DataFrame] | None:

    import tarfile
    tar = C.GEO["GSE145154"]
    d = os.path.join(C.WORK, "bulk", "GSE145154")
    if not os.path.exists(os.path.join(d, "GSM4307515_N-1-LVP_barcodes.tsv.gz")):
        if not os.path.exists(tar):
            return None
        os.makedirs(d, exist_ok=True)
        with tarfile.open(tar) as tf:
            tf.extractall(d)
    try:
        import anndata as ad
    except Exception:
        return None
    files = sorted(glob.glob(os.path.join(d, "*_matrix.mtx.gz")))
    sums, meta = {}, []
    for f in files:
        s = os.path.basename(f).replace("_matrix.mtx.gz", "").split("_", 1)[1]

        if not re.match(r"^(N-|DCM-|ICM-|RM-)", s):
            continue
        feat = f.replace("_matrix.mtx.gz", "_features.tsv.gz")
        with gzip.open(feat, "rt") as fh:
            genes = [l.split("\t")[0] for l in fh]
        X = ad.read_mtx(f).X
        X = np.asarray(X.todense()) if hasattr(X, "todense") else np.asarray(X)
        sums[s] = pd.Series(np.asarray(X.sum(1)).ravel(), index=genes)
        meta.append({"sample": s, "condition": "NF" if s.startswith("N-") else "HF"})
    if not sums:
        return None
    mat = pd.DataFrame(sums)
    mat = np.log2(mat / mat.sum(0) * 1e6 + 1)
    mat.index.name = "gene"
    pheno = pd.DataFrame(meta)
    pheno["group"] = pheno["condition"]
    return mat, pheno

def analysis_for(mat: pd.DataFrame, pheno: pd.DataFrame, cohort: str,
                 contrast: str) -> pd.DataFrame:

    if "group" not in pheno.columns:
        pheno = pheno.assign(group=pheno["condition"])
    sub = pheno[pheno["group"].isin(contrast)].copy()
    if len(sub) < 2 or not all((sub["group"] == g).any() for g in contrast):
        raise ValueError(
            f"{cohort}: both groups {contrast} require at least one sample"
        )
    m = mat[sub["sample"].to_numpy()]
    X = pd.DataFrame({
        "disease": (sub["group"] == contrast[0]).astype(float).to_numpy(),
    }, index=sub["sample"])
    if "sex" in sub and sub["sex"].notna().all() and sub["sex"].nunique() <= 3:
        X["sex_male"] = sub["sex"].astype(str).str.lower().str[0].map(
            {"m": 1.0, "f": 0.0}).to_numpy()
    if "age" in sub and pd.to_numeric(sub["age"], errors="coerce").notna().all():
        X["age"] = pd.to_numeric(sub["age"]).to_numpy()
    X.insert(0, "intercept", 1.0)
    res = _lm_de(m, X, "disease")
    res["cohort"] = cohort
    res["contrast"] = f"{contrast[0]}_vs_{contrast[1]}"
    res["n_case"] = int((sub["group"] == contrast[0]).sum())
    res["n_control"] = int((sub["group"] == contrast[1]).sum())
    return res

def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    n_done = 0

    if os.path.exists(os.path.join(OUT, "GSE141910")):
        try:
            mat, pheno = load_gse141910()
            print(f"GSE141910: {mat.shape[0]} genes x {mat.shape[1]} samples "
                  f"({(pheno['condition'] == 'HF').sum()} HF / "
                  f"{(pheno['condition'] == 'NF').sum()} NF)")
            print("  aetiologies:", pheno.loc[pheno["condition"] == "HF",
                                              "aetiology"].value_counts().to_dict())
            for tag, keep in (("HF_vs_NF", ("HF", "NF")),
                              ("DCM_vs_NF", None)):
                sub = pheno
                if keep is None:
                    sub = pheno[pheno["aetiology"].eq("DCM") |
                                (pheno["condition"] == "NF")].copy()
                    sub["group"] = np.where(sub["condition"] == "NF", "NF", "HF")
                res = analysis_for(mat, sub, "GSE141910", ("HF", "NF"))
                IO.write_table(res, C.work("bulk", f"GSE141910_DE_{tag}.tsv.gz"))
                print(f"  {tag}: {len(res)} genes, p<0.05 {(res['p'] < 0.05).sum()}")
                n_done += 1
        except Exception as exc:
            print("GSE141910 failed:", exc)

    if os.path.exists(C.GEO["GSE116250"]):
        mat, pheno = load_gse116250()
        print(f"GSE116250: {mat.shape[0]} genes x {mat.shape[1]} samples "
              f"({pheno['group'].value_counts().to_dict()})")
        for contrast in (("DCM", "NF"), ("ICM", "NF")):
            res = analysis_for(mat, pheno, "GSE116250", contrast)
            IO.write_table(res, C.work("bulk",
                                       f"GSE116250_DE_{contrast[0]}_vs_NF.tsv.gz"))
            print(f"  {contrast[0]} vs NF: {len(res)} genes, "
                  f"p<0.05 {(res['p'] < 0.05).sum()}")
            n_done += 1

    pb = load_gse145154_pseudobulk()
    if pb is not None:
        mat, pheno = pb
        print(f"GSE145154 pseudo-bulk: {mat.shape[0]} genes x {mat.shape[1]} samples")
        res = analysis_for(mat, pheno, "GSE145154", ("HF", "NF"))
        IO.write_table(res, C.work("bulk", "GSE145154_pseudobulk_DE_HF_vs_NF.tsv.gz"))
        n_done += 1

    print(f"wrote {n_done} DE tables to {OUT}")
    if n_done == 0:
        raise FileNotFoundError(
            "No required ventricular bulk-expression datasets were processed."
        )
    return 0

if __name__ == "__main__":
    with IO.step_log("step04b_bulk_validation"):
        raise SystemExit(main())

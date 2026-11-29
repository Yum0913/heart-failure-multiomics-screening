from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "common"))

import hf_config as C
import hf_genes as GN
import hf_io as IO
import hf_stats as S

CELL_MARKERS = {
    "cardiomyocyte": ["TTN", "MYH7", "TNNT2", "MYBPC3", "NPPA", "ACTC1",
                      "TNNI3", "MYL2", "RYR2", "PLN"],
    "fibroblast": ["DCN", "COL1A1", "COL3A1", "POSTN", "LUM", "FBLN1",
                   "COL1A2", "FN1"],
    "endothelial": ["PECAM1", "VWF", "CDH5", "EGFL7", "FABP4", "AQP1"],
    "myeloid": ["CD163", "LYZ", "CD68", "CSF1R", "ITGAM", "FCGR3A"],
    "lymphoid": ["CD3E", "IL7R", "CD2", "SKAP1", "THEMIS", "CD8A"],
    "pericyte": ["ABCC9", "RGS5", "PDGFRB", "NOTCH3", "KCNJ8"],
    "adipocyte": ["ADIPOQ", "PLIN1", "GPAM", "LEP", "CIDEC"],
}

def atlas_gene_sets(top_n: int = 200) -> dict[str, list[str]]:

    gm = C.work("rna", "gene_celltype_matrix.tsv.gz")
    sp = C.work("rna", "celltype_specificity.tsv")
    if not (os.path.exists(gm) and os.path.exists(sp)):
        return {}
    s = IO.read_table(sp)
    s["gene"] = s["gene"].astype(str)
    sets = {}
    for ct, sub in s.groupby("top_cell_type"):
        sub = sub[np.isfinite(sub["Tau"])].sort_values("Tau", ascending=False)
        sets[ct] = sub["gene"].head(top_n).tolist()
    return sets

def magma_set_test(gene_z: pd.Series, gene_sets: dict[str, list[str]],
                   n_perm: int = 10000, seed: int = C.SEED) -> pd.DataFrame:

    rng = np.random.default_rng(seed)
    z = gene_z.dropna().sort_values()
    universe = z.index.to_numpy()
    ranks = pd.Series(np.arange(1, len(z) + 1), index=universe)
    out = []
    for name, genes in gene_sets.items():
        hit = [g for g in genes if g in ranks.index]
        if len(hit) < 5:
            continue
        obs = float(ranks.loc[hit].mean())
        null = np.empty(n_perm)
        for i in range(n_perm):
            null[i] = ranks.iloc[rng.integers(0, len(ranks), len(hit))].mean()
        p = float((null >= obs).mean())
        out.append({"cell_type": name, "n_genes": len(hit),
                    "mean_rank": obs, "expected_rank": float(len(ranks) / 2),
                    "p": p})
    res = pd.DataFrame(out)
    if len(res):
        res["FDR"] = S.bh_fdr(res["p"])
    return res

def main() -> int:
    cohort = sys.argv[1] if len(sys.argv) > 1 else "META_HERMES_FinnGen"
    att = C.out(f"locus_layer_attribution_{cohort}.tsv")
    if not os.path.exists(att):
        raise FileNotFoundError(
            "Missing locus-layer attribution table. Run "
            "08_mediation/01_layer_classification.py first: " + att
        )
    a = pd.read_csv(att, sep="\t")
    gt = GN.load()

    os.makedirs(C.work("celltype"), exist_ok=True)
    rows = []
    over = C.work("atac", "top_pip_variant_ccre_overlap.tsv")
    peaks = C.work("atac", "ccre_all_peaks.tsv.gz")
    has_atac = os.path.exists(over) and os.path.exists(peaks)
    if not has_atac:
        missing = [p for p in (over, peaks) if not os.path.exists(p)]
        raise FileNotFoundError(
            "The cell-type/chromatin assignment requires top-PIP-variant "
            "cCRE overlap inputs:\n  " + "\n  ".join(missing)
        )

    if has_atac:
        o = IO.read_table(over)
        pk = IO.read_table(peaks)
        pk = pk[pk["is_ccre"]]
        for lid, sub in o[o["in_cCRE"]].groupby("locus_id"):
            hit = pk[(pk["chrom"].astype(str) == str(sub["CHR"].iloc[0]))]
            best = {}
            for r in sub.itertuples():
                m = hit[(hit["start"] <= r.BP38 - 1) & (hit["end"] > r.BP38 - 1)]
                for ct, count in m["best_celltype"].value_counts().items():
                    best[ct] = best.get(ct, 0) + int(
                        count)
            if best:
                rows.append({"locus_id": lid,
                             "cell_type_chromatin": max(best, key=best.get),
                             "n_top_pip_in_ccre": len(sub)})
    ct_tab = pd.DataFrame(rows)
    if ct_tab.empty:
        raise RuntimeError("No top-PIP variants overlapped cell-type cCREs.")

    if "cell_type_chromatin" not in ct_tab:
        ct_tab["cell_type_chromatin"] = np.nan
    ct_tab["cell_type"] = ct_tab["cell_type_chromatin"]
    IO.write_table(ct_tab, C.work("celltype", "locus_celltype_assignment.tsv"))
    print("locus cell-type assignment:")
    print(ct_tab.head(20).to_string(index=False))

    merged = a.merge(ct_tab[["locus_id", "cell_type"]], on="locus_id",
                     how="left")
    merged = merged[(merged["class"] != "unclassified")
                    & merged["cell_type"].notna()]
    if len(merged) >= 4:
        tab = pd.crosstab(merged["cell_type"], merged["class"])
        IO.write_table(tab.reset_index(), C.work("celltype", "celltype_layer_table.tsv"))
        merged.to_csv(C.work("celltype", "locus_celltype_layer.tsv"), sep="\t",
                      index=False)
        if tab.shape[0] >= 2 and tab.shape[1] >= 2:
            chi2, p, dof, _ = stats.chi2_contingency(tab, correction=False)
            v = S.cramers_v(tab.to_numpy())
            print(f"cell type x layer: chi2={chi2:.2f} dof={dof} p={p:.3g} "
                  f"Cramer's V={v:.3f}")
            IO.write_table(pd.DataFrame([{"chi2": chi2, "dof": dof, "p": p,
                                          "cramers_v": v, "n_loci": len(merged)}]),
                           C.work("celltype", "celltype_layer_test.tsv"))

    gwas = IO.read_table(C.work("gwas", f"{cohort}.qc.parquet"),
                         columns=["CHR", "BP", "P"])
    gwas["CHR"] = gwas["CHR"].astype(str)
    gwas["chi2"] = stats.chi2.isf(np.clip(gwas["P"].to_numpy(float), 1e-300, 1), 1)
    gene_z = {}
    for chrom, sub in gwas.groupby("CHR"):
        gp = gt[gt["chr"] == chrom]
        if gp.empty:
            continue
        bp = sub["BP"].to_numpy()
        x2 = sub["chi2"].to_numpy()
        for g in gp.itertuples():
            lo = np.searchsorted(bp, g.start - 10_000)
            hi = np.searchsorted(bp, g.end + 10_000)
            if hi - lo < 5:
                continue
            m = float(x2[lo:hi].mean())
            gene_z[g.symbol] = float((m - 1.0) / np.sqrt(2.0 / (hi - lo)))
    sets = atlas_gene_sets()
    if sets:
        print(f"using atlas-derived cell-type gene sets "
              f"({len(sets)} types, top 200 specific genes each)")
    else:
        print("atlas not processed yet - using the curated marker panel "
              "(low power; reported as such)")
        sets = CELL_MARKERS
    res = magma_set_test(pd.Series(gene_z), sets)
    if len(res):
        IO.write_table(res, C.work("celltype", "celltype_enrichment_magma_style.tsv"))
        print("MAGMA-style cell-type enrichment:")
        print(res.to_string(index=False))
    return 0

if __name__ == "__main__":
    with IO.step_log("step09_celltype"):
        raise SystemExit(main())

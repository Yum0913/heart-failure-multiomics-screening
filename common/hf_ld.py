from __future__ import annotations

import functools
import os

import numpy as np
import pandas as pd

import hf_config as C

VCF_TMPL = "ALL.chr{c}.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.vcf.gz"
SUPERPOP_SAMPLES = {"EUR": 503, "EAS": 504, "AFR": 661, "SAS": 489, "AMR": 347}
MISSING_GT = 0xFF

@functools.lru_cache(maxsize=4)
def load_panel(path=None):
    path = path or C.REF["kg_panel"]
    df = pd.read_csv(path, sep="\t")
    df.columns = [c.strip() for c in df.columns]
    df["sample"] = df["sample"].astype(str)
    return df

def pop_samples(pop="EUR", panel=None):
    panel = load_panel() if panel is None else panel
    col = "super_pop" if pop in SUPERPOP_SAMPLES else "pop"
    return panel.loc[panel[col] == pop, "sample"].tolist()

def vcf_path(chrom):
    c = str(chrom).replace("chr", "")
    return os.path.join(C.REF["kg_dir"], VCF_TMPL.format(c=c))

def gt_code(gt):

    if not gt or gt[0] in "./":
        return MISSING_GT
    a = gt[0]
    b = gt[2] if len(gt) > 2 else gt[-1]
    if a == "." or b == ".":
        return MISSING_GT
    return (1 if a == "1" else 0) + (1 if b == "1" else 0)

class PanelReader:

    def __init__(self, pop="EUR"):
        self.pop = pop
        self.samples = pop_samples(pop)
        self._idx = {}
        self._tbx = {}

    def _tabix(self, chrom):
        import hf_bgzf
        key = str(chrom)
        if key not in self._tbx:
            path = vcf_path(chrom)
            if not os.path.exists(path):
                raise FileNotFoundError(path)
            self._tbx[key] = hf_bgzf.TabixFile(path)
        return self._tbx[key]

    def sample_indices(self, chrom, header_samples):
        key = str(chrom)
        if key not in self._idx:
            pos = {s: i for i, s in enumerate(header_samples)}
            self._idx[key] = {s: pos[s] for s in self.samples if s in pos}
        mapping = self._idx[key]
        if not mapping:
            raise RuntimeError(f"no {self.pop} samples matched in {chrom}")
        return np.array([mapping[s] for s in self.samples if s in mapping], int)

    def region(self, chrom, start, end, max_variants=40000):
        tbx = self._tabix(chrom)
        header_samples = None
        for line in tbx.header_lines():
            if line.startswith("#CHROM"):
                header_samples = line.rstrip("\n").split("\t")[9:]
        if header_samples is None:
            raise RuntimeError("VCF header not readable: " + str(chrom))
        keep = self.sample_indices(chrom, header_samples)

        rsid, pos, refs, alts, gts = [], [], [], [], []
        for rec in tbx.fetch(str(chrom), max(0, int(start) - 1), int(end)):
            f = rec.split("\t")
            if len(f) < 10:
                continue
            ref, alt = f[3], f[4]
            if len(ref) != 1 or len(alt) != 1 or "," in alt:
                continue
            cols = f[9:]
            rsid.append(f[2])
            pos.append(int(f[1]))
            refs.append(ref)
            alts.append(alt)
            gts.append(np.fromiter((gt_code(cols[i]) for i in keep),
                                   dtype=np.uint8, count=len(keep)))
            if len(rsid) >= max_variants:
                break
        if not rsid:
            return pd.DataFrame(columns=["rsid", "chrom", "pos", "ref", "alt",
                                         "af", "gt"])
        G = np.vstack(gts)
        valid = G < MISSING_GT
        af = np.where(valid.sum(1) > 0,
                      np.where(valid, G, 0).sum(1) / (2 * np.maximum(valid.sum(1), 1)),
                      np.nan)
        return pd.DataFrame({"rsid": rsid, "chrom": str(chrom), "pos": pos,
                             "ref": refs, "alt": alts, "af": af,
                             "gt": list(G)})

def ld_matrix(gt):

    X = np.asarray(gt, dtype=np.float32)
    if X.ndim == 1:
        X = X[None, :]
    X = np.where(X >= 0xFE, np.nan, X)
    mu = np.nanmean(X, axis=1, keepdims=True)
    X = np.where(np.isnan(X), mu, X)
    Xc = X - X.mean(axis=1, keepdims=True)
    sd = Xc.std(axis=1, keepdims=True)
    sd[sd == 0] = 1.0
    Z = Xc / sd
    R = (Z @ Z.T) / X.shape[1]
    return np.clip(np.nan_to_num(R), -1.0, 1.0)

def ld_subset(chrom, start, end, rsids, pop="EUR", reader=None):

    reader = reader or PanelReader(pop)
    reg = reader.region(chrom, start, end)
    if reg.empty:
        return np.zeros((0, 0)), [], np.array([])
    lookup = {}
    for i, r in enumerate(reg["rsid"]):
        if r != "." and r not in lookup:
            lookup[r] = i
    kept = [r for r in rsids if r in lookup]
    if not kept:
        return np.zeros((0, 0)), [], np.array([])
    rows = reg["gt"].to_numpy()
    M = ld_matrix(np.vstack([rows[lookup[r]] for r in kept]))
    af = np.array([reg["af"].iloc[lookup[r]] for r in kept], float)
    return M, kept, af

COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}

def alleles_agree(ea, oa, alt, ref):

    ea, oa, alt, ref = (str(x).upper() for x in (ea, oa, alt, ref))
    if ea == alt and oa == ref:
        return 1
    if ea == ref and oa == alt:
        return -1
    if COMPLEMENT.get(ea) == alt and COMPLEMENT.get(oa) == ref:
        return -1
    if COMPLEMENT.get(ea) == ref and COMPLEMENT.get(oa) == alt:
        return 1
    return 0

def match_region(chrom, start, end, gwas, pop="EUR", reader=None,
                 min_maf=0.01, drop_ambiguous=True, region=None):

    reader = reader or PanelReader(pop)
    reg = region if region is not None else reader.region(chrom, start, end)
    if reg.empty or gwas is None or len(gwas) == 0:
        return gwas.iloc[0:0].copy(), np.zeros((0, 0)), {"n_matched": 0}
    by_pos = {}
    for i, p in enumerate(reg["pos"]):
        by_pos.setdefault(int(p), i)
    keep_idx, flips, af = [], [], []
    for _, row in gwas.iterrows():
        i = by_pos.get(int(row["BP"]))
        if i is None:
            continue
        f = alleles_agree(row["EA"], row["OA"], reg["alt"].iloc[i],
                          reg["ref"].iloc[i])
        if f == 0:
            continue
        if min(reg["af"].iloc[i], 1 - reg["af"].iloc[i]) < min_maf:
            continue
        if drop_ambiguous and _ambiguous(row["EA"], row["OA"]):
            continue
        keep_idx.append(i)
        flips.append(f)
        af.append(reg["af"].iloc[i])
    if not keep_idx:
        return gwas.iloc[0:0].copy(), np.zeros((0, 0)), {"n_matched": 0}
    pos_set = {int(reg["pos"].iloc[i]) for i in keep_idx}
    sel = gwas[gwas["BP"].astype(int).isin(pos_set)].copy()

    sel = sel.sort_values("BP")
    rows, order, afl = [], [], []
    for _, row in sel.iterrows():
        i = by_pos[int(row["BP"])]
        rows.append(reg["gt"].iloc[i])
        order.append(alleles_agree(row["EA"], row["OA"], reg["alt"].iloc[i],
                                   reg["ref"].iloc[i]))
        afl.append(reg["af"].iloc[i])
    R = ld_matrix(np.vstack(rows))

    d = np.array(order, float)
    R = R * np.outer(d, d)
    sel = sel.assign(
        panel_alt=[reg["alt"].iloc[by_pos[int(p)]] for p in sel["BP"]],
        panel_ref=[reg["ref"].iloc[by_pos[int(p)]] for p in sel["BP"]],
        af_panel=afl, allele_flip=order)
    return sel.reset_index(drop=True), R, {
        "n_matched": len(sel), "n_panel_window": len(reg),
        "median_maf_panel": float(np.median(np.minimum(afl, 1 - np.array(afl))))
        if afl else np.nan}

def _ambiguous(a, b):
    s = {str(a).upper(), str(b).upper()}
    return s in ({"A", "T"}, {"C", "G"})

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

def gc_lambda(pvals: np.ndarray) -> float:

    p = np.asarray(pvals, dtype=float)
    p = p[np.isfinite(p) & (p > 0) & (p <= 1)]
    if p.size == 0:
        return np.nan
    return float(np.median(stats.chi2.isf(p, 1)) / stats.chi2.ppf(0.5, 1))

def qq_data(pvals: np.ndarray, n_max: int = 200_000) -> pd.DataFrame:
    p = np.sort(np.asarray(pvals, dtype=float))
    p = p[np.isfinite(p) & (p > 0) & (p <= 1)]
    if p.size > n_max:
        idx = np.unique(np.linspace(0, p.size - 1, n_max).astype(int))
        p = p[idx]
    n = p.size
    exp = (np.arange(1, n + 1) - 0.5) / n
    return pd.DataFrame({"expected_p": exp,
                         "observed_p": p,
                         "expected_chisq": stats.chi2.isf(exp, 1),
                         "observed_chisq": stats.chi2.isf(p, 1)})

def wald_ratio(b_exp: float, se_exp: float, b_out: float, se_out: float,
               r_exp_out: float = 0.0) -> tuple[float, float]:

    ratio = b_out / b_exp
    se = np.sqrt(se_out ** 2 / b_exp ** 2
                 - 2 * r_exp_out * b_out * se_out / b_exp ** 3
                 + b_out ** 2 * se_exp ** 2 / b_exp ** 4)
    return float(ratio), float(se)

def _ivw_weights(b_exp, se_out):
    return 1.0 / np.asarray(se_out, dtype=float) ** 2

def ivw(b_exp, se_exp, b_out, se_out,
        correlations=None) -> tuple[float, float, float, float]:

    b_exp = np.asarray(b_exp, float)
    se_exp = np.asarray(se_exp, float)
    b_out = np.asarray(b_out, float)
    se_out = np.asarray(se_out, float)

    ratios = b_out / b_exp
    if correlations is not None and len(b_exp) > 1:
        R = np.asarray(correlations, float)
        w = np.linalg.pinv(R)
        num = b_exp @ w @ ratios
        den = b_exp @ w @ b_exp
        beta = num / den
        se = np.sqrt(1.0 / den)
        resid = ratios - beta
        Q = float(resid @ w @ resid)
        df = len(b_exp) - 1
    else:
        w = _ivw_weights(b_exp, se_out)
        beta = float(np.sum(w * b_exp * b_out) / np.sum(w * b_exp ** 2))
        se = float(np.sqrt(1.0 / np.sum(w * b_exp ** 2)))
        Q = float(np.sum(w * (ratios - beta) ** 2))
        df = len(b_exp) - 1
    q_p = float(stats.chi2.sf(Q, df)) if df >= 1 else np.nan
    return beta, se, Q, q_p

def mr_egger(b_exp, se_exp, b_out, se_out) -> dict:

    b_exp = np.asarray(b_exp, float)
    se_exp = np.asarray(se_exp, float)
    b_out = np.asarray(b_out, float)
    se_out = np.asarray(se_out, float)
    w = 1.0 / se_out ** 2
    X = np.column_stack([np.ones_like(b_exp), b_exp])
    W = np.diag(w)
    XtWX = X.T @ W @ X
    cov = np.linalg.pinv(XtWX)
    coef = cov @ X.T @ W @ b_out
    resid = b_out - X @ coef
    df = max(len(b_exp) - 2, 1)
    sigma2 = float(resid @ W @ resid / df)
    cov = cov * sigma2
    intercept, slope = coef[0], coef[1]
    se_i, se_s = np.sqrt(cov[0, 0]), np.sqrt(cov[1, 1])
    p_i = float(2 * stats.norm.sf(abs(intercept / se_i))) if se_i > 0 else np.nan
    return {"egger_intercept": float(intercept), "egger_intercept_se": float(se_i),
            "egger_intercept_p": p_i, "egger_slope": float(slope),
            "egger_slope_se": float(se_s)}

def weighted_median(b_exp, se_exp, b_out, se_out,
                    n_boot: int = 10_000, seed: int = 20260926) -> tuple[float, float]:

    b_exp = np.asarray(b_exp, float)
    se_exp = np.asarray(se_exp, float)
    b_out = np.asarray(b_out, float)
    se_out = np.asarray(se_out, float)
    ratio = b_out / b_exp

    w = (se_out ** 2 / b_exp ** 2 + b_out ** 2 * se_exp ** 2 / b_exp ** 4)
    w = 1.0 / w

    def _wmed(weights: np.ndarray) -> float:
        order = np.argsort(ratio)
        r, wt = ratio[order], weights[order]
        wt = wt / wt.sum()
        cw = np.cumsum(wt) - 0.5 * wt
        k = np.searchsorted(cw, 0.5)
        k = min(max(k, 1), len(r) - 1)
        return float(r[k - 1] + (r[k] - r[k - 1])
                     * (0.5 - cw[k - 1]) / (cw[k] - cw[k - 1]))

    point = _wmed(w)
    rng = np.random.default_rng(seed)
    bs = np.empty(n_boot)
    for i in range(n_boot):
        j = rng.integers(0, len(ratio), len(ratio))
        bs[i] = _wmed(w[j])
    return point, float(np.std(bs, ddof=1))

def steiger(b_exp: float, se_exp: float, b_out: float, se_out: float,
            n_exp: float, n_out: float,
            prevalence: float = 0.05) -> dict:

    r_exp = b_exp ** 2 / (b_exp ** 2 + se_exp ** 2 * n_exp)
    r_out = b_out ** 2 / (b_out ** 2 + se_out ** 2 * n_out)
    correct = r_exp > r_out

    n_eff = min(n_exp, n_out)
    z = np.arctanh(np.sqrt(min(r_exp, 0.999))) - np.arctanh(np.sqrt(min(r_out, 0.999)))
    p = float(2 * stats.norm.sf(abs(z) * np.sqrt(max(n_eff - 3, 1))))
    return {"r2_exposure": float(r_exp), "r2_outcome": float(r_out),
            "steiger_z": float(z), "steiger_p": p, "steiger_correct": bool(correct)}

def f_statistic(b_exp: float, se_exp: float) -> float:
    return float(b_exp ** 2 / se_exp ** 2)

def mediation_product(b_rna: float, b_prot: float, b_total: float) -> float:

    if b_total == 0:
        return np.nan
    return float(b_rna * b_prot / b_total)

def bootstrap_ci(values: np.ndarray, stat=np.mean, n_boot: int = 1000,
                  seed: int = 20260926, alpha: float = 0.05) -> dict:
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if v.size == 0:
        return {"point": np.nan, "lo": np.nan, "hi": np.nan, "n": 0}
    rng = np.random.default_rng(seed)
    bs = np.array([stat(rng.choice(v, v.size, replace=True))
                   for _ in range(n_boot)])
    return {"point": float(stat(v)),
            "lo": float(np.quantile(bs, alpha / 2)),
            "hi": float(np.quantile(bs, 1 - alpha / 2)),
            "n": int(v.size)}

def bh_fdr(pvals) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    ok = np.isfinite(p)
    out = np.full(p.shape, np.nan)
    pv = p[ok]
    n = pv.size
    if n == 0:
        return out
    order = np.argsort(pv)
    ranked = pv[order]
    q = ranked * n / (np.arange(1, n + 1))
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    inv = np.empty(n, int)
    inv[order] = np.arange(n)
    out[ok] = q[inv]
    return out

def cramers_v(table: np.ndarray) -> float:

    t = np.asarray(table, dtype=float)
    chi2 = stats.chi2_contingency(t, correction=False)[0]
    n = t.sum()
    if n == 0:
        return np.nan
    phi2 = chi2 / n
    r, k = t.shape
    phi2c = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rc = r - ((r - 1) ** 2) / (n - 1)
    kc = k - ((k - 1) ** 2) / (n - 1)
    denom = min(kc - 1, rc - 1)
    return float(np.sqrt(phi2c / denom)) if denom > 0 else np.nan

def odds_ratio_ci(a: int, b: int, c: int, d: int) -> dict:

    a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    or_ = (a * d) / (b * c)
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return {"OR": float(or_), "lo": float(np.exp(np.log(or_) - 1.96 * se)),
            "hi": float(np.exp(np.log(or_) + 1.96 * se))}

def cohens_kappa(a, b) -> float:
    a = np.asarray(a)
    b = np.asarray(b)
    if a.size == 0:
        return np.nan
    labels = sorted(set(a.tolist()) | set(b.tolist()))
    idx = {l: i for i, l in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)))
    for x, y in zip(a, b):
        m[idx[x], idx[y]] += 1
    n = m.sum()
    po = np.trace(m) / n
    pe = float((m.sum(0) @ m.sum(1)) / n ** 2)
    return float((po - pe) / (1 - pe)) if pe < 1 else np.nan

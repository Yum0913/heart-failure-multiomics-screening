from __future__ import annotations

import bisect
import gzip

import numpy as np

import hf_config as C

def _norm(c: str) -> str:
    c = str(c)
    return c[3:] if c.lower().startswith("chr") else c

class Chain:
    def __init__(self, path: str):
        rows = []
        qnames: list[str] = []
        qidx: dict[str, int] = {}
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt") as fh:
            cur = None
            for line in fh:
                if line.startswith("#"):
                    continue
                f = line.split()
                if not f:
                    continue
                if f[0] == "chain":
                    cur = [_norm(f[2]), int(f[5]), _norm(f[7]), int(f[10]),
                           f[9], int(f[8]), float(f[1])]
                    if cur[2] not in qidx:
                        qidx[cur[2]] = len(qnames)
                        qnames.append(cur[2])
                else:
                    size = int(f[0])
                    dt = int(f[1]) if len(f) > 2 else 0
                    dq = int(f[2]) if len(f) > 2 else 0
                    rows.append([cur[0], cur[1], cur[1] + size, qidx[cur[2]],
                                 cur[3], cur[4] == "-", cur[5], cur[6]])
                    cur[1] += size + dt
                    cur[3] += size + dq
        A = np.array(rows, dtype=object)
        self.qnames = qnames
        self.index: dict[str, tuple] = {}
        tnames = A[:, 0]
        for tn in np.unique(tnames):
            sub = A[tnames == tn]
            tstart = sub[:, 1].astype(np.int64)
            tend = sub[:, 2].astype(np.int64)
            qid = sub[:, 3].astype(np.int64)
            qstart = sub[:, 4].astype(np.int64)
            neg = sub[:, 5].astype(bool)
            qsize = sub[:, 6].astype(np.int64)
            score = sub[:, 7].astype(np.float64)
            o = np.argsort(tstart, kind="stable")
            tstart, tend, qid, qstart, neg, qsize, score = (
                tstart[o], tend[o], qid[o], qstart[o], neg[o], qsize[o],
                score[o])
            self.index[str(tn)] = (tstart, tend, qid, qstart, neg, qsize,
                                   score, np.maximum.accumulate(tend))

    def lift(self, chrom: str, pos0: int):

        ent = self.index.get(_norm(chrom))
        if ent is None:
            return None
        tstart, tend, qid, qstart, neg, qsize, score, cummax_end = ent
        i = bisect.bisect_right(tstart, pos0) - 1
        best_score, best_i = -1.0, None
        while i >= 0 and cummax_end[i] > pos0:
            if tstart[i] <= pos0 < tend[i] and score[i] > best_score:
                best_score, best_i = score[i], i
            i -= 1
        if best_i is None:
            return None
        j = best_i
        off = pos0 - tstart[j]
        if neg[j]:
            q = (qsize[j] - 1) - (qstart[j] + off)
            return self.qnames[qid[j]], int(q), -1
        return self.qnames[qid[j]], int(qstart[j] + off), 1

_CACHE: dict[str, Chain] = {}

def load(path: str | None = None) -> Chain:
    path = path or C.REF["chain"]
    if path not in _CACHE:
        _CACHE[path] = Chain(path)
    return _CACHE[path]

def lift_frame(df, chrom_col="CHR", pos_col="BP", chain=None,
               out_chr="CHR38", out_pos="BP38"):

    chain = chain or load()
    ch, bp = [], []
    for c, p in zip(df[chrom_col], df[pos_col]):
        r = chain.lift(str(c), int(p) - 1)
        if r is None:
            ch.append(None)
            bp.append(np.nan)
        else:
            ch.append(r[0])
            bp.append(r[1] + 1)
    out = df.copy()
    out[out_chr] = ch
    out[out_pos] = bp
    return out

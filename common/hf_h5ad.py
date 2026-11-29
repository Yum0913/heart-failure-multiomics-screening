from __future__ import annotations

import numpy as np
import pandas as pd

class Matrix:

    def __init__(self, node, shape):
        self.node = node
        self.shape = shape
        enc = ""
        try:
            enc = node.attrs["encoding-type"]
            enc = enc.decode() if isinstance(enc, bytes) else str(enc)
        except Exception:
            enc = "dense"
        self.encoding = enc
        if enc in ("csr_matrix", "csc_matrix"):
            self.data = node["data"][:]
            self.indices = node["indices"][:]
            self.indptr = node["indptr"][:]
        self._sp = None

    def as_scipy(self):

        if self._sp is None:
            import scipy.sparse as sp
            if self.encoding == "csr_matrix":
                self._sp = sp.csr_matrix((self.data, self.indices, self.indptr),
                                         shape=self.shape)
            elif self.encoding == "csc_matrix":
                m = sp.csc_matrix((self.data, self.indices, self.indptr),
                                  shape=self.shape)
                self._sp = m.tocsr()
                self.data = self.indices = self.indptr = None
            else:
                self._sp = np.asarray(self.node[:])
        return self._sp

    def rows(self, lo: int, hi: int) -> np.ndarray:

        if self.encoding == "csr_matrix":
            out = np.zeros((hi - lo, self.shape[1]), dtype=self.data.dtype)
            for i in range(lo, hi):
                a, b = self.indptr[i], self.indptr[i + 1]
                out[i - lo, self.indices[a:b]] = self.data[a:b]
            return out
        arr = self.node[:]
        if self.encoding == "csc_matrix":
            return np.asarray(arr.todense())[lo:hi] if hasattr(arr, "todense") \
                else np.asarray(arr)[lo:hi]
        return np.asarray(arr)[lo:hi]

    def to_dense(self) -> np.ndarray:
        return self.rows(0, self.shape[0])

    def column_means(self, chunk: int = 4096) -> np.ndarray:
        n = self.shape[0]
        acc = np.zeros(self.shape[1], dtype=np.float64)
        for s in range(0, n, chunk):
            acc += self.rows(s, min(s + chunk, n)).sum(axis=0)
        return acc / max(n, 1)

    def rows_cols(self, lo: int, hi: int, cols: np.ndarray) -> np.ndarray:

        if self.encoding == "csc_matrix":
            m = self.as_scipy()
            return np.asarray(m[lo:hi][:, cols].todense())
        if self.encoding != "csr_matrix":
            return self.rows(lo, hi)[:, cols]
        a0, a1 = int(self.indptr[lo]), int(self.indptr[hi])
        idx = self.indices[a0:a1]
        dat = self.data[a0:a1]
        counts = np.diff(self.indptr[lo:hi + 1])
        row_of = np.repeat(np.arange(hi - lo), counts)
        lookup = np.full(self.shape[1], -1, dtype=np.int64)
        lookup[cols] = np.arange(len(cols))
        mapped = lookup[idx]
        mask = mapped >= 0
        out = np.zeros((hi - lo, len(cols)), dtype=dat.dtype)
        np.add.at(out, (row_of[mask], mapped[mask]), dat[mask])
        return out

    def columns(self, cols):

        if self.encoding not in ("csc_matrix", "csr_matrix"):
            arr = self.rows(0, self.shape[0])
            for c in np.sort(np.unique(np.asarray(cols))):
                yield c, np.nonzero(arr[:, c])[0], arr[:, c][arr[:, c] != 0]
            return
        cols = np.sort(np.unique(np.asarray(cols, dtype=np.int64)))
        if cols.size == 0:
            return
        runs = []
        start = prev = int(cols[0])
        for c in cols[1:]:
            c = int(c)
            if c == prev + 1:
                prev = c
            else:
                runs.append((start, prev))
                start = prev = c
        runs.append((start, prev))
        for c0, c1 in runs:
            a0, a1 = int(self.indptr[c0]), int(self.indptr[c1 + 1])
            d = self.data[a0:a1]
            ix = self.indices[a0:a1]
            for c in range(c0, c1 + 1):
                b0 = int(self.indptr[c]) - a0
                b1 = int(self.indptr[c + 1]) - a0
                yield c, ix[b0:b1], d[b0:b1]

def _decode(x):
    return x.decode() if isinstance(x, (bytes, np.bytes_)) else str(x)

def read_dataframe(group) -> pd.DataFrame:

    idx = group["_index"][:]
    index = pd.Index([_decode(i) for i in idx], name="_index")
    cols = {}
    col_order = group.attrs.get("column-order")
    if col_order is not None:
        col_order = [_decode(c) for c in col_order]
    else:
        col_order = list(group.keys())
    for k in col_order:
        if k not in group or k == "_index":
            continue
        node = group[k]
        keys = node.keys() if hasattr(node, "keys") else []
        if "categories" in keys and "codes" in keys:
            cats = [_decode(c) for c in node["categories"][:]]
            v = np.array(
                [cats[i] if i >= 0 else None for i in node["codes"][:]],
                dtype=object,
            )
            cols[k] = v
            continue
        try:
            v = node[:]
        except Exception:
            continue
        if isinstance(v, np.ndarray) and v.dtype.kind == "S":
            v = np.array([_decode(x) for x in v], dtype=object)
        elif isinstance(v, np.ndarray) and v.dtype.kind == "O":
            v = np.array([_decode(x) for x in v], dtype=object)
        cols[k] = v
    return pd.DataFrame(cols, index=index)

class H5AD:
    def __init__(self, path: str):
        import h5py
        self.path = path
        self.f = h5py.File(path, "r")
        self.obs = read_dataframe(self.f["obs"])
        self.var = read_dataframe(self.f["var"])
        shape = tuple(int(x) for x in self.f["X"].attrs["shape"]) \
            if "shape" in self.f["X"].attrs else \
            (len(self.obs), len(self.var))
        self.shape = (shape[0], shape[1])
        self.X = Matrix(self.f["X"], self.shape)
        self.obsm = {}
        if "obsm" in self.f:
            for k in self.f["obsm"]:
                try:
                    self.obsm[k] = self.f["obsm"][k][:]
                except Exception:
                    pass
        self.var_names = self.var.index

    def close(self):
        self.f.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

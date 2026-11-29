from __future__ import annotations

import gzip
import io
import struct
import urllib.error
import urllib.request
import zlib

MAX_BIN = 37450
HTTP_CHUNK = 1 << 18

class HTTPFile(io.RawIOBase):

    def __init__(self, url: str, chunk: int = HTTP_CHUNK, timeout: int = 90,
                 retries: int = 5):
        self.url = url
        self.chunk = chunk
        self.timeout = timeout
        self.retries = retries
        self.pos = 0
        self._buf = b""
        self._buf_start = 0
        self.size = self._probe_size()

    def _request(self, start: int, end: int) -> bytes:
        last = None
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(self.url, headers={
                    "User-Agent": "hf-multiomics/1.0", "Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    if r.status not in (200, 206):
                        raise IOError(f"HTTP {r.status}")
                    data = r.read()
                    if r.status == 200 and start > 0 and len(data) > start:
                        data = data[start:]
                    return data
            except Exception as exc:
                last = exc
                sleep_ms = min(8000, 300 * (2 ** attempt))
                import time as _t
                _t.sleep(sleep_ms / 1000.0)
        raise IOError(f"range read failed for {self.url}: {last}")

    def _probe_size(self) -> int:
        req = urllib.request.Request(self.url, method="HEAD",
                                     headers={"User-Agent": "hf-multiomics/1.0"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return int(r.headers.get("Content-Length", 0))

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off if whence == 0 else (
            self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def tell(self) -> int:
        return self.pos

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = (self.size - self.pos) if self.size else self.chunk
        if n == 0:
            return b""
        parts, remaining = [], n
        while remaining > 0:
            off = self.pos - self._buf_start
            if not (0 <= off < len(self._buf)):
                self._fill()
                off = self.pos - self._buf_start
                if not (0 <= off < len(self._buf)):
                    break
            chunk = self._buf[off:off + remaining]
            if not chunk:
                break
            parts.append(chunk)
            self.pos += len(chunk)
            remaining -= len(chunk)
        return b"".join(parts)

    def _fill(self) -> None:
        start = (self.pos // self.chunk) * self.chunk
        end = min(start + self.chunk - 1, self.size - 1) if self.size else \
            start + self.chunk - 1
        self._buf = self._request(start, end)
        self._buf_start = start

class BgzfReader:

    def __init__(self, path: str):
        self.path = path
        if str(path).lower().startswith(("http://", "https://")):
            self.fh = HTTPFile(path)
            self.remote = True
        else:
            self.fh = open(path, "rb")
            self.remote = False

    def close(self) -> None:
        self.fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def read_block(self, coffset: int) -> tuple[bytes, int]:

        self.fh.seek(coffset)
        head = self._read_exact(12)
        if len(head) < 12:
            return b"", coffset
        if head[:2] != b"\x1f\x8b":
            raise ValueError(f"not a BGZF block at {coffset}")
        xlen = struct.unpack("<H", head[10:12])[0]
        extra = self._read_exact(xlen)
        bsize = None
        i = 0
        while i + 4 <= len(extra):
            si1, si2, slen = extra[i], extra[i + 1], struct.unpack("<H", extra[i + 2:i + 4])[0]
            if si1 == 66 and si2 == 67 and slen == 2:
                bsize = struct.unpack("<H", extra[i + 4:i + 6])[0]
                break
            i += 4 + slen

        if bsize:
            body_len = max(bsize + 1 - 12 - xlen - 8, 1)
        else:
            body_len = 65536
        body = self._read_exact(body_len)
        data = zlib.decompress(body, -15)
        nxt = coffset + (bsize + 1 if bsize else 12 + xlen + len(body) + 8)
        return data, nxt

    def _read_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.fh.read(n - len(buf))
            if not chunk:
                break
            buf += chunk
        return bytes(buf)

    def read_virtual(self, voffset: int, length: int | None = None) -> bytes:

        coffset, uoffset = voffset >> 16, voffset & 0xFFFF
        out = bytearray()
        while True:
            data, nxt = self.read_block(coffset)
            out += data[uoffset:]
            if length is not None and len(out) >= length:
                break
            if nxt == coffset:
                break
            coffset, uoffset = nxt, 0

            if not data:
                break
        return bytes(out[:length]) if length is not None else bytes(out)

class TabixFile:

    def __init__(self, path: str):
        self.path = path
        self.reader = BgzfReader(path)
        if str(path).lower().startswith(("http://", "https://")):
            tbi_url = path + ".tbi"
            for attempt in range(5):
                try:
                    raw = urllib.request.urlopen(
                        urllib.request.Request(
                            tbi_url, headers={"User-Agent": "hf-multiomics/1.0"}),
                        timeout=90).read()
                    break
                except Exception:
                    import time as _t
                    _t.sleep(1.5 * (attempt + 1))
            else:
                raise IOError("cannot fetch index " + tbi_url)
            self._idx = parse_tbi(gzip.decompress(raw))
        else:
            with gzip.open(path + ".tbi", "rb") as fh:
                self._idx = parse_tbi(fh.read())

    def close(self) -> None:
        self.reader.close()

    def header_lines(self) -> list[str]:
        out = []
        coff = 0
        for _ in range(400):
            data, nxt = self.reader.read_block(coff)
            if not data:
                break
            for line in data.decode("utf-8", "replace").split("\n"):
                if line.startswith("#"):
                    out.append(line)
                elif line:
                    return out
            coff = nxt
        return out

    def fetch(self, contig: str, start: int, end: int):

        tid = self._idx["seqnames"].get(contig)
        if tid is None:
            return
        cs = max(self._idx["col_seq"] - 1, 0)
        cb = max(self._idx["col_beg"] - 1, 1)
        bins = reg2bins(start, end)
        chunks = []
        for b in bins:
            for c in self._idx["bins"].get((tid, b), []):
                chunks.append(c)
        if not chunks:
            return
        chunks.sort()
        merged = [list(chunks[0])]
        for c in chunks[1:]:
            if c[0] <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], c[1])
            else:
                merged.append(list(c))
        for c0, c1 in merged:
            for line in _iter_lines(self.reader, c0, c1):
                f = line.split("\t", cb + 1)
                if len(f) <= max(cs, cb):
                    continue
                try:
                    pos = int(f[cb])
                except ValueError:
                    continue
                if f[cs] != contig or pos - 1 >= end:
                    continue

                if pos - 1 < start:
                    continue
                yield line

def _iter_lines(reader: BgzfReader, vstart: int, vend: int):

    buf = b""
    c, u = vstart >> 16, vstart & 0xFFFF
    while True:
        if ((c << 16) | u) >= vend:
            break
        data, nxt = reader.read_block(c)
        if not data or nxt <= c:
            break
        buf += data[u:]
        c, u = nxt, 0
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            if line:
                yield line.decode("utf-8", "replace")
    if buf:
        yield buf.decode("utf-8", "replace")

def reg2bins(beg: int, end: int) -> list[int]:

    end -= 1
    lst = [0]
    for (start_shift, offset) in ((26, 1), (23, 9), (20, 73), (17, 585), (14, 4681)):
        for k in range(offset + (beg >> start_shift), offset + (end >> start_shift) + 1):
            lst.append(k)
    return lst

def parse_tbi(raw: bytes) -> dict:

    p = 0
    magic = raw[p:p + 4]
    if magic != b"TBI\x01":
        raise ValueError("not a tabix index")
    p += 4
    n_ref, fmt, col_seq, col_beg, col_end, meta, skip, l_nm = struct.unpack(
        "<8i", raw[p:p + 32])
    p += 32
    names = raw[p:p + l_nm].split(b"\x00")
    p += l_nm
    seqnames = {}
    for i, nm in enumerate(names):
        if nm:
            seqnames[nm.decode()] = i

    bins: dict[tuple[int, int], list[list[int]]] = {}
    linear: dict[int, list[int]] = {}
    for ref in range(n_ref):
        n_bin = struct.unpack("<i", raw[p:p + 4])[0]
        p += 4
        for _ in range(n_bin):
            bin_id, n_chunk = struct.unpack("<Ii", raw[p:p + 8])
            p += 8
            chunks = []
            for _ in range(n_chunk):
                c0, c1 = struct.unpack("<QQ", raw[p:p + 16])
                p += 16
                chunks.append([c0, c1])
            bins[(ref, bin_id)] = chunks
        n_intv = struct.unpack("<i", raw[p:p + 4])[0]
        p += 4
        ints = list(struct.unpack("<%dQ" % n_intv, raw[p:p + 8 * n_intv]))
        p += 8 * n_intv
        linear[ref] = ints
    return {"seqnames": seqnames, "bins": bins, "linear": linear,
            "col_seq": col_seq, "col_beg": col_beg, "col_end": col_end,
            "meta": meta}

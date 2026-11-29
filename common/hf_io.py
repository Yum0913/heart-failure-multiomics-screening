from __future__ import annotations

import contextlib
import datetime as _dt
import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time

import pandas as pd

import hf_config as C

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

class Tee:

    def __init__(self, path: str):
        self.fh = open(path, "a", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, data: str) -> int:
        self.stdout.write(data)
        self.fh.write(data)
        return len(data)

    def flush(self) -> None:
        self.stdout.flush()
        self.fh.flush()

    def close(self) -> None:
        self.fh.close()

@contextlib.contextmanager
def step_log(name: str):

    os.makedirs(C.LOGS, exist_ok=True)
    path = os.path.join(C.LOGS, f"{name}.log")
    tee = Tee(path)
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = tee
    t0 = time.time()
    rec = {
        "step": name,
        "argv": sys.argv,
        "cwd": os.getcwd(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "start": _dt.datetime.now().isoformat(timespec="seconds"),
        "seed": C.SEED,
    }
    try:
        print(f"\n===== {name} @ {rec['start']} =====")
        print("cmd:", " ".join(sys.argv))
        yield rec
        rec["status"] = "ok"
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
        rec["status"] = "ok" if code == 0 else "failed"
        rec["exit_code"] = code
        raise
    except BaseException as exc:
        rec["status"] = "failed"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        rec["seconds"] = round(time.time() - t0, 1)
        rec["end"] = _dt.datetime.now().isoformat(timespec="seconds")
        print(f"===== {name} {rec['status']} in {rec['seconds']}s =====")
        sys.stdout, sys.stderr = old_out, old_err
        tee.flush()
        tee.close()
        with open(os.path.join(C.LOGS, "run_manifest.jsonl"), "a",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

def read_table(path: str, **kw) -> pd.DataFrame:

    if "columns" in kw and not path.endswith(".parquet"):
        kw["usecols"] = kw.pop("columns")
    if path.endswith(".parquet"):
        return pd.read_parquet(path, **kw)
    if path.endswith((".tsv", ".tsv.gz", ".txt", ".txt.gz")):
        kw.setdefault("sep", "\t")
        return pd.read_csv(path, **kw)
    if path.endswith((".csv", ".csv.gz")):
        return pd.read_csv(path, **kw)
    raise ValueError(f"unknown table type: {path}")

def write_table(df: pd.DataFrame, path: str, index: bool = False) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if path.endswith(".parquet"):
        df.to_parquet(path, index=index)
    elif path.endswith((".tsv", ".tsv.gz", ".txt", ".txt.gz")):
        df.to_csv(path, sep="\t", index=index)
    elif path.endswith((".csv", ".csv.gz")):
        df.to_csv(path, index=index)
    else:
        raise ValueError(f"unknown table type: {path}")
    return path

def md5sum(path: str, blocks: int = 1 << 22) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(blocks), b""):
            h.update(b)
    return h.hexdigest()

def exists(*paths: str) -> bool:
    return all(os.path.exists(p) for p in paths)

def require(*paths: str) -> None:
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError("missing input(s):\n  " + "\n  ".join(missing))

def env_versions(path: str | None = None) -> str:

    path = path or C.log("env_versions.txt")
    lines = [f"# frozen {_dt.datetime.now().isoformat(timespec='seconds')}",
             f"python {sys.version}"]
    try:
        from importlib.metadata import version
        for pkg in ["numpy", "pandas", "scipy", "anndata", "scikit-learn",
                    "pyarrow", "h5py"]:
            try:
                lines.append(f"{pkg} {version(pkg)}")
            except Exception:
                pass
    except Exception:
        pass

    rscript = (
        os.environ.get("RSCRIPT")
        or shutil.which("Rscript")
        or shutil.which("Rscript.exe")
    )
    if not rscript:
        lines.append("R unavailable: Rscript was not found on PATH")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        return path
    try:
        out = subprocess.run(
            [rscript, "-e",
             "cat(R.version.string,'\\n');"
             "for(p in c('susieR','coloc','data.table'))"
             "cat(p, tryCatch(as.character(packageVersion(p)),"
             "error=function(e)'NA'),'\\n')"],
            capture_output=True, text=True, timeout=180, encoding="utf-8",
            errors="replace")
        lines.append("--- R ---")
        lines.append((out.stdout or "").strip())
    except Exception as exc:
        lines.append(f"R unavailable: {exc}")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return path

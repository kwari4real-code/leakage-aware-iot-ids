"""Raw-file discovery, local staging with SHA-256 checksums, and resumable chunked reading.

Supported inputs: a .csv / .csv.gz / .parquet file, a .zip containing CSV file(s), or a
directory of such files (CICIoT2023 is distributed as many CSV parts).
"""
import csv
import gzip
import hashlib
import io
import shutil
import zipfile
from collections import deque
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import pandas as pd

from . import config as C
from .utils import ensure_dir, load_json, save_json

DATA_SUFFIXES = (".csv", ".csv.gz", ".parquet")
SKIP_WORDS = ("feature", "readme", "description", "licen")


@dataclass
class Source:
    path: Path              # file on Drive
    member: str = None      # CSV member inside a zip
    rel: str = ""           # stable identifier used in logs and checksums

    @property
    def kind(self):
        n = self.path.name.lower()
        if self.member:
            return "zipcsv"
        if n.endswith(".parquet"):
            return "parquet"
        if n.endswith(".gz"):
            return "gz"
        return "csv"


def _is_data_name(name):
    low = name.lower()
    return low.endswith(DATA_SUFFIXES) and not any(w in low for w in SKIP_WORDS)


def discover_sources(path):
    """Return the ordered list of data sources for a dataset path. Order fixes the row IDs."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {path}")
    out = []
    if path.is_dir():
        files = sorted([p for p in path.rglob("*") if p.is_file() and _is_data_name(p.name)],
                       key=lambda p: str(p.relative_to(path)))
        zips = sorted(p for p in path.rglob("*.zip"))
        if not files and zips:
            for z in zips:
                out.extend(discover_sources(z))
            return out
        names = [p.name.lower() for p in files]
        if any(n.startswith("merged") for n in names) and any(n.startswith("part-") for n in names):
            raise RuntimeError(
                "Directory contains both 'Merged*.csv' and 'part-*.csv' files. These are two packagings of the "
                "same CICIoT2023 data; using both would double-count every flow. Point the path at ONE of them.")
        out = [Source(p, None, str(p.relative_to(path))) for p in files]
    elif path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            members = sorted(m for m in zf.namelist() if _is_data_name(Path(m).name) and not m.endswith("/"))
        if not members:
            raise RuntimeError(f"No data CSV found inside {path}")
        out = [Source(path, m, f"{path.name}::{m}") for m in members]
    elif _is_data_name(path.name) or path.suffix.lower() == ".csv":
        out = [Source(path, None, path.name)]
    else:
        raise RuntimeError(f"Unsupported dataset file: {path}")
    if not out:
        raise RuntimeError(f"No data files found under {path}")
    return out


def show_tree(root, depth=3, max_entries=40):
    """Print a shallow directory tree to help set dataset paths (Drive searches are slow, so depth is limited)."""
    root = Path(root)

    def walk(p, d, prefix):
        if d > depth:
            return
        try:
            entries = sorted(p.iterdir(), key=lambda x: (x.is_file(), x.name.lower()))
        except PermissionError:
            return
        for i, e in enumerate(entries):
            if i >= max_entries:
                print(prefix + f"... ({len(entries) - max_entries} more)")
                break
            size = f"  [{e.stat().st_size / 1e9:.2f} GB]" if e.is_file() else "/"
            print(prefix + e.name + size)
            if e.is_dir():
                walk(e, d + 1, prefix + "    ")
    print(str(root) + "/")
    walk(root, 1, "    ")


# ------------------------------------------------------------------ staging + checksums
def _checksum_file(project_root):
    return Path(project_root) / "provenance" / "raw_checksums.json"


def stage_local(src, project_root, logger=None):
    """Copy the raw file to local disk (if enabled and space allows), computing SHA-256 while copying.
    Returns the path to read from. Checksums are recorded once in provenance/raw_checksums.json."""
    ck_path = _checksum_file(project_root)
    sums = load_json(ck_path, {})
    key = str(src.path)
    size = src.path.stat().st_size
    if not C.STAGE_TO_LOCAL:
        if key not in sums:
            sums[key] = {"bytes": size, "sha256": sha256_file(src.path)}
            save_json(sums, ck_path)
        return src.path
    ensure_dir(C.LOCAL_CACHE)
    dst = C.LOCAL_CACHE / (hashlib.md5(key.encode()).hexdigest()[:10] + "_" + src.path.name)
    if dst.exists() and dst.stat().st_size == size:
        if key not in sums:                      # local copy from an earlier session: record its checksum once
            sums[key] = {"bytes": size, "sha256": sha256_file(dst)}
            save_json(sums, ck_path)
        return dst
    free = shutil.disk_usage(C.LOCAL_CACHE).free
    if free < 1.2 * size:
        if logger:
            logger.warning(f"Not enough local disk to stage {src.path.name}; reading directly from Drive.")
        if key not in sums:
            sums[key] = {"bytes": size, "sha256": sha256_file(src.path)}
            save_json(sums, ck_path)
        return src.path
    if logger:
        logger.info(f"Staging {src.path.name} ({size / 1e9:.2f} GB) to local disk ...")
    h = hashlib.sha256()
    tmp = dst.with_suffix(dst.suffix + ".part")
    with open(src.path, "rb") as fi, open(tmp, "wb") as fo:
        for block in iter(lambda: fi.read(16 * 1024 * 1024), b""):
            h.update(block)
            fo.write(block)
    tmp.replace(dst)
    digest = h.hexdigest()
    if key in sums and sums[key]["sha256"] != digest:
        raise RuntimeError(f"Checksum changed for {src.path}: the raw file differs from the one used earlier.")
    sums[key] = {"bytes": size, "sha256": digest}
    save_json(sums, ck_path)
    return dst


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------ reading
def _open_text(src, local_path):
    if src.kind == "zipcsv":
        zf = zipfile.ZipFile(local_path)
        return io.TextIOWrapper(zf.open(src.member), encoding="utf-8-sig", newline="")
    if src.kind == "gz":
        return gzip.open(local_path, "rt", encoding="utf-8-sig", newline="")
    return open(local_path, "r", encoding="utf-8-sig", newline="")


def read_header(src, local_path):
    if src.kind == "parquet":
        import pyarrow.parquet as pq
        return [c.strip() for c in pq.ParquetFile(local_path).schema_arrow.names]
    with _open_text(src, local_path) as f:
        return [c.strip() for c in next(csv.reader([f.readline()]))]


def iter_chunks(src, local_path, chunk_rows, start_chunk=0, str_cols=()):
    """Yield (chunk_index, first_row_number, DataFrame), starting at `start_chunk`.
    Rows already processed are skipped without parsing, so resuming is cheap."""
    if src.kind == "parquet":
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(local_path)
        offset = 0   # batch sizes can be smaller at row-group boundaries, so row numbers use a running offset
        for ci, batch in enumerate(pf.iter_batches(batch_size=chunk_rows)):
            n = batch.num_rows
            if ci >= start_chunk:
                df = batch.to_pandas()
                df.columns = [c.strip() for c in df.columns]
                yield ci, offset, df
            offset += n
        return
    f = _open_text(src, local_path)
    try:
        header = [c.strip() for c in next(csv.reader([f.readline()]))]
        skip = start_chunk * chunk_rows
        if skip:
            deque(islice(f, skip), maxlen=0)        # skip lines without parsing
        dtype = {c: str for c in header if c in set(str_cols)}
        try:
            reader = pd.read_csv(f, header=None, names=header, chunksize=chunk_rows,
                                 low_memory=False, dtype=dtype)
            for k, df in enumerate(reader):
                if len(df) == 0:          # resumed exactly at end of file
                    return
                ci = start_chunk + k
                yield ci, ci * chunk_rows, df
        except pd.errors.EmptyDataError:  # nothing left after the already-processed chunks
            return
    finally:
        f.close()

"""Stage 4.1 (schema) and 4.2 (full-data integrity pass with row fingerprints).

Pass 1 reads every raw row once, in chunks, and stores per row only:
row_id, class label, a 'bad' flag (missing/inf/non-numeric) and three 128-bit fingerprints:
  space A = all candidate features (everything except meta/identifier and label columns)
  space B = A minus identifier-like fields       -> the main modelling feature space; deduplication uses B
  space C = B minus ablation columns (ports / suspected artefacts) -> used to quantify duplicates
            that appear only once those columns are removed (shortcut-ablation diagnostics)
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .sources import discover_sources, iter_chunks, read_header, stage_local
from .taxonomy import MISSING_LABEL, build_canonicaliser, ciciot_category
from .utils import Stages, ensure_dir, load_json, save_json, save_parquet


# ------------------------------------------------------------------ schema
def _resolve(name, columns):
    if name is None:
        return None
    for c in columns:
        if c.lower() == name.lower():
            return c
    return None


def build_schema(spec, root, logger):
    sources = discover_sources(spec["path"])
    headers = {}
    for s in sources:
        headers[s.rel] = read_header(s, s.path)   # header read straight from Drive (cheap)
    first = headers[sources[0].rel]
    inconsistent = {k: sorted(set(v) ^ set(first)) for k, v in headers.items() if set(v) != set(first)}
    if inconsistent:
        raise RuntimeError(f"Column sets differ between source files (symmetric differences): {inconsistent}")

    label_col = _resolve(spec["label_col"], first)
    if label_col is None:
        raise RuntimeError(f"Label column '{spec['label_col']}' not found. Columns: {first}")
    binary_col = _resolve(spec["binary_col"], first)
    meta = [c for c in (_resolve(m, first) for m in spec["meta_cols"]) if c]
    missing_meta = [m for m in spec["meta_cols"] if _resolve(m, first) is None]
    excluded = set(meta) | {label_col} | ({binary_col} if binary_col else set())
    candidate = [c for c in first if c not in excluded]

    def present(lst):
        return [c for c in (_resolve(x, candidate) for x in lst) if c]

    id_like = present(spec["id_like_cols"])
    ablation = present(spec["ablation_drop_cols"])
    categorical = present(spec["categorical_cols"])
    space_b = [c for c in candidate if c not in id_like]
    space_c = [c for c in space_b if c not in ablation]

    warnings = []
    for role, wanted, got in [("meta", spec["meta_cols"], meta), ("id_like", spec["id_like_cols"], id_like),
                              ("ablation", spec["ablation_drop_cols"], ablation),
                              ("categorical", spec["categorical_cols"], categorical)]:
        miss = [w for w in wanted if _resolve(w, first) is None]
        if miss:
            warnings.append(f"{role} columns not found in file: {miss}")
    suspicious = [c for c in candidate if re.search(r"(addr|^ipv4_|time|stamp|millis|flow_id|^id$|_id$)", c, re.I)
                  and c not in id_like and not re.search(r"duration", c, re.I)]
    if suspicious:
        warnings.append(f"Candidate features whose names suggest identifiers or time; review before modelling: {suspicious}")

    schema = dict(
        dataset=spec["name"], kind=spec["kind"],
        sources=[{"rel": s.rel, "path": str(s.path), "member": s.member, "bytes": s.path.stat().st_size}
                 for s in sources],
        columns=first, n_columns=len(first),
        label_col=label_col, binary_col=binary_col,
        meta_cols=meta, missing_meta_cols=missing_meta,
        candidate_features=candidate, id_like_cols=id_like, ablation_drop_cols=ablation,
        categorical_cols=categorical, space_A=candidate, space_B=space_b, space_C=space_c,
        n_candidate=len(candidate), n_space_B=len(space_b), n_space_C=len(space_c),
        warnings=warnings,
    )
    for w in warnings:
        logger.warning(w)
    logger.info(f"Schema: {len(first)} columns; label='{label_col}', binary='{binary_col}'; "
                f"{len(candidate)} candidate features, {len(space_b)} in main space B, {len(space_c)} in space C.")
    return schema, sources


# ------------------------------------------------------------------ per-chunk preparation (shared by pass 1 and pass 2)
def prepare_chunk(df, schema, canon):
    df.columns = [c.strip() for c in df.columns]
    if set(df.columns) != set(schema["columns"]):
        raise RuntimeError(f"Chunk columns differ from schema: {sorted(set(df.columns) ^ set(schema['columns']))}")
    lab_raw = df[schema["label_col"]]
    lab_missing = (lab_raw.isna() | (lab_raw.astype(str).str.strip() == "")).to_numpy()
    labels = np.array(lab_raw.map(canon).astype(object).to_numpy(), dtype=object)  # writable copy
    labels[lab_missing] = MISSING_LABEL
    raw = df[schema["candidate_features"]]
    X = raw.apply(pd.to_numeric, errors="coerce").astype("float64")
    nonnum = (X.isna() & raw.notna()).sum().to_numpy()
    arr = X.to_numpy()
    nan_m = np.isnan(arr)
    inf_m = np.isinf(arr)
    bad = (nan_m | inf_m).any(axis=1) | lab_missing
    out = dict(labels=labels, X=X, bad=bad, nonnum=nonnum, nan_cols=nan_m.sum(0), inf_cols=inf_m.sum(0))
    if schema["binary_col"]:
        b = pd.to_numeric(df[schema["binary_col"]], errors="coerce").to_numpy()
        ok = ~lab_missing
        out["binary_mismatch"] = int(np.sum(((b == 1) != (labels != "Benign"))[ok]))
    else:
        out["binary_mismatch"] = None
    out["meta"] = df[schema["meta_cols"]].copy() if schema["meta_cols"] else None
    return out


def fingerprint(X, cols):
    sub = X[cols] + 0.0   # +0.0 normalises -0.0 to 0.0
    h1 = pd.util.hash_pandas_object(sub, index=False, hash_key=C.HASH_KEYS[0]).to_numpy(np.uint64)
    h2 = pd.util.hash_pandas_object(sub, index=False, hash_key=C.HASH_KEYS[1]).to_numpy(np.uint64)
    return h1, h2


def _colstats(X):
    a = X.to_numpy()
    fin = np.isfinite(a)
    a0 = np.where(fin, a, np.nan)
    with np.errstate(all="ignore"):
        return pd.DataFrame({
            "feature": X.columns,
            "n_finite": fin.sum(0),
            "min": np.nanmin(np.where(fin.any(0), a0, 0), axis=0),
            "max": np.nanmax(np.where(fin.any(0), a0, 0), axis=0),
            "sum": np.nansum(a0, axis=0),
            "n_zero": (a0 == 0).sum(0),
            "n_negative": (a0 < 0).sum(0),
        })


def make_row_ids(file_idx, start, n):
    return (np.int64(file_idx) << np.int64(40)) + np.arange(start, start + n, dtype=np.int64)


def _done_chunks(part_dir, fi):
    done = set()
    for p in Path(part_dir).glob(f"f{fi:04d}_c*.parquet"):
        done.add(int(p.stem.split("_c")[1]))
    k = 0
    while k in done:
        k += 1
    return k


def _check_params(root, sources, logger):
    params = {"chunk_rows": C.CHUNK_ROWS, "hash_keys": list(C.HASH_KEYS), "sources": [s.rel for s in sources]}
    p = Path(root) / "audit" / "params.json"
    old = load_json(p)
    if old is not None and old != params:
        raise RuntimeError(
            f"Processing parameters changed since this dataset was started:\nold={old}\nnew={params}\n"
            "Restore the original CHUNK_ROWS / sources, or delete the dataset folder to restart cleanly.")
    save_json(params, p)


# ------------------------------------------------------------------ pass 1
def run_pass1(spec, root, schema, sources, logger, max_chunks=None):
    root = Path(root)
    _check_params(root, sources, logger)
    canon = build_canonicaliser((spec.get("expected_counts") or {}).keys())
    parts, cstats, infos, fdone = (ensure_dir(root / "audit" / d) for d in ("parts", "colstats", "chunkinfo", "files"))
    str_cols = [schema["label_col"]] + ([schema["binary_col"]] if schema["binary_col"] else []) + schema["meta_cols"]
    processed = 0
    for fi, src in enumerate(sources):
        if (fdone / f"f{fi:04d}.done").exists():
            continue
        start_chunk = _done_chunks(parts, fi)
        local = stage_local(src, C.PROJECT_ROOT, logger)
        logger.info(f"[pass1] {src.rel}: starting at chunk {start_chunk}")
        for ci, start, df in iter_chunks(src, local, C.CHUNK_ROWS, start_chunk, str_cols):
            r = prepare_chunk(df, schema, canon)
            n = len(df)
            rec = {"row_id": make_row_ids(fi, start, n), "label": r["labels"].astype(str), "bad": r["bad"]}
            if spec["kind"] == "ciciot":
                cats = np.array([ciciot_category(x) for x in r["labels"]], dtype=object)
                if any(c is None for c in cats):
                    unknown = sorted({l for l, c in zip(r["labels"], cats) if c is None})
                    raise RuntimeError(f"Unmapped CICIoT2023 labels: {unknown}. Update taxonomy.py before continuing.")
                rec["cat8"] = cats.astype(str)
            for space in ("A", "B", "C"):
                h1, h2 = fingerprint(r["X"], schema[f"space_{space}"])
                rec[f"h{space}1"], rec[f"h{space}2"] = h1, h2
            cs = _colstats(r["X"])
            cs["n_nan"], cs["n_inf"], cs["n_nonnumeric"] = r["nan_cols"], r["inf_cols"], r["nonnum"]
            save_parquet(cs, cstats / f"f{fi:04d}_c{ci:05d}.parquet")
            save_json({"file": src.rel, "chunk": ci, "first_row": start, "n_rows": n,
                       "binary_mismatch": r["binary_mismatch"]}, infos / f"f{fi:04d}_c{ci:05d}.json")
            save_parquet(pd.DataFrame(rec), parts / f"f{fi:04d}_c{ci:05d}.parquet")   # written last = chunk complete
            processed += 1
            if ci % 10 == 0:
                logger.info(f"[pass1] {src.rel}: chunk {ci} done (rows {start:,}-{start + n - 1:,})")
            if max_chunks is not None and processed >= max_chunks:
                logger.info("[pass1] stopping early (max_chunks reached) - rerun to resume")
                return False
        total = sum(load_json(p)["n_rows"] for p in infos.glob(f"f{fi:04d}_c*.json"))
        save_json({"file": src.rel, "n_rows": total}, fdone / f"f{fi:04d}.done")
        logger.info(f"[pass1] {src.rel}: complete, {total:,} rows")
    return True

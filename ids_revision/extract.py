"""Stage 4.4: second pass over the raw files, extracting only the working-set rows.

Outputs (per dataset):
  workset/features.parquet  row_id, label, [cat8], all candidate features as float64
  workset/meta.parquet      row_id + meta columns (IPs, timestamps) - NEVER model inputs; kept for
                            leakage diagnostics and the optional temporal-block split
Integrity checks: extracted row count equals the selected count, every label re-read in pass 2
equals the label stored in pass 1, and every row's space-B fingerprint is unchanged.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .audit import _done_chunks, fingerprint, make_row_ids, prepare_chunk
from .sources import iter_chunks, stage_local
from .taxonomy import build_canonicaliser
from .utils import ensure_dir, load_json, save_json, save_parquet


def run_pass2(spec, root, schema, sources, logger, max_chunks=None):
    root = Path(root)
    ids = pd.read_parquet(root / "workset" / "workset_ids.parquet")
    sel = ids["row_id"].to_numpy()
    sel_label = dict(zip(ids["row_id"].to_numpy(), ids["label"].to_numpy()))
    canon = build_canonicaliser((spec.get("expected_counts") or {}).keys())
    pdir, mdir, fdone = (ensure_dir(root / "extract" / d) for d in ("parts", "meta", "files"))
    str_cols = [schema["label_col"]] + ([schema["binary_col"]] if schema["binary_col"] else []) + schema["meta_cols"]
    file_of = (sel >> 40).astype(np.int64)
    processed = 0
    for fi, src in enumerate(sources):
        if (fdone / f"f{fi:04d}.done").exists():
            continue
        wanted = np.sort(sel[file_of == fi])
        if len(wanted) == 0:
            save_json({"file": src.rel, "n_selected": 0}, fdone / f"f{fi:04d}.done")
            continue
        start_chunk = _done_chunks(pdir, fi)
        local = stage_local(src, C.PROJECT_ROOT, logger)
        logger.info(f"[pass2] {src.rel}: {len(wanted):,} rows to extract, starting at chunk {start_chunk}")
        for ci, start, df in iter_chunks(src, local, C.CHUNK_ROWS, start_chunk, str_cols):
            rid = make_row_ids(fi, start, len(df))
            pos = np.searchsorted(wanted, rid)
            hit = (pos < len(wanted)) & (wanted[np.minimum(pos, len(wanted) - 1)] == rid)
            out = pd.DataFrame()
            meta = pd.DataFrame()
            if hit.any():
                sub = df.loc[hit].reset_index(drop=True)
                r = prepare_chunk(sub, schema, canon)
                if r["bad"].any():
                    raise RuntimeError("A selected row contains missing/inf values in pass 2 - raw file changed?")
                out = r["X"].copy()
                out.insert(0, "label", r["labels"].astype(str))
                out.insert(0, "row_id", rid[hit])
                exp_lab = np.array([sel_label[x] for x in rid[hit]])
                if not np.array_equal(exp_lab, out["label"].to_numpy().astype(str)):
                    raise RuntimeError("Label mismatch between pass 1 and pass 2 - raw file changed?")
                h1, h2 = fingerprint(r["X"], schema["space_B"])
                out["_hB1"], out["_hB2"] = h1, h2
                if r["meta"] is not None:
                    meta = r["meta"].copy()
                    meta.insert(0, "row_id", rid[hit])
                    for c in meta.columns[1:]:
                        meta[c] = meta[c].astype(str)
            save_parquet(meta, mdir / f"f{fi:04d}_c{ci:05d}.parquet")
            save_parquet(out, pdir / f"f{fi:04d}_c{ci:05d}.parquet")
            processed += 1
            if max_chunks is not None and processed >= max_chunks:
                logger.info("[pass2] stopping early (max_chunks reached) - rerun to resume")
                return False
        save_json({"file": src.rel, "n_selected": int(len(wanted))}, fdone / f"f{fi:04d}.done")
    return True


def assemble(spec, root, schema, logger, audit_root=None):
    """Combine pass-2 parts into the final working-set files and verify them against pass 1.
    `audit_root`: dataset folder holding the pass-1 fingerprints (defaults to `root`)."""
    root = Path(root)
    audit_root = Path(audit_root or root)
    ids = pd.read_parquet(root / "workset" / "workset_ids.parquet")
    parts = [pd.read_parquet(p) for p in sorted((root / "extract" / "parts").glob("*.parquet"))]
    feats = pd.concat([p for p in parts if len(p)], ignore_index=True).sort_values("row_id").reset_index(drop=True)
    if len(feats) != len(ids) or not np.array_equal(feats["row_id"].to_numpy(), ids["row_id"].to_numpy()):
        raise RuntimeError(f"Extracted {len(feats):,} rows but {len(ids):,} were selected.")
    # verify fingerprints against pass 1, reading only the selected rows of each part (memory-light)
    sel = feats["row_id"].to_numpy()
    got = []
    for p in sorted((audit_root / "audit" / "parts").glob("*.parquet")):
        t = pd.read_parquet(p, columns=["row_id", "hB1", "hB2"])
        got.append(t[np.isin(t["row_id"].to_numpy(), sel)])
    a = pd.concat(got, ignore_index=True).sort_values("row_id")
    if not (np.array_equal(a["row_id"].to_numpy(), sel)
            and np.array_equal(a["hB1"].to_numpy(), feats["_hB1"].to_numpy())
            and np.array_equal(a["hB2"].to_numpy(), feats["_hB2"].to_numpy())):
        raise RuntimeError("Fingerprints differ between pass 1 and pass 2 - raw data not stable.")
    feats = feats.drop(columns=["_hB1", "_hB2"])
    feats.insert(2, "ambiguous", ids["ambiguous"].to_numpy())
    if "cat8" in ids:
        feats.insert(2, "cat8", ids["cat8"].to_numpy())
    save_parquet(feats, root / "workset" / "features.parquet")
    metas = [pd.read_parquet(p) for p in sorted((root / "extract" / "meta").glob("*.parquet"))]
    metas = [m for m in metas if len(m)]
    if metas:
        meta = pd.concat(metas, ignore_index=True).sort_values("row_id").reset_index(drop=True)
        save_parquet(meta, root / "workset" / "meta.parquet")
    logger.info(f"[assemble] working set verified: {len(feats):,} rows x {feats.shape[1] - 2} columns")
    return len(feats)

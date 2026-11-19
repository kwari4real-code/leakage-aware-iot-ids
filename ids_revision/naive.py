"""Naive-protocol control (approved 2026-11-05).

Purpose: quantify how much exact-duplicate flows inflate reported performance when a study samples raw flows
and splits them at random WITHOUT deduplication (the common practice).
Everything except deduplication is identical to the main protocol: same raw files, same validity filter,
same per-class caps and sampling seed, same feature set ('main'), same preprocessing, same hyperparameters
(tuned on the deduplicated data), same models (LightGBM, MLP-D), splits 0-2.

Outputs live in a sibling dataset folder  datasets/<name>__naive/  and results/<name>__naive/ .
Each run reports the full naive test set and its 'novel' subset (test flows with no exact copy among the
training flows); the gap between the two, and between naive and deduplicated results, is the inflation.
"""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .dedup import load_array, load_parts
from .extract import assemble, run_pass2
from .sources import discover_sources
from .splits import make_splits
from .taxonomy import MISSING_LABEL
from .utils import Stages, ensure_dir, get_logger, load_json, save_json, save_parquet

SUFFIX = "__naive"
NAIVE_SEEDS = (0, 1, 2)
NAIVE_MODELS = ("lgbm", "mlp_d")


def naive_name(name):
    return name + SUFFIX


def base_name(name):
    return name[:-len(SUFFIX)] if name.endswith(SUFFIX) else name


def build_naive_workset(name, logger=None):
    """Select capped rows from ALL valid raw rows (duplicates kept), extract them and split at random."""
    base = C.PROJECT_ROOT / "datasets" / name
    root = ensure_dir(C.PROJECT_ROOT / "datasets" / naive_name(name))
    st = Stages(root)
    log = logger or get_logger(f"naive.{name}", root / "logs" / "naive.log")
    if st.done("splits"):
        return "complete"
    schema = load_json(base / "schema.json")
    spec = dict(C.DATASETS[name])
    if not st.done("select"):
        # memory-light: class labels stay as small integer codes (tens of millions of rows on Colab's RAM)
        df = load_parts(base, ["label", "bad"] + (["cat8"] if spec["kind"] == "ciciot" else []))
        rid = load_array(base, "row_id", len(df), np.int64)
        good = ~df["bad"].to_numpy()
        cats = list(df["label"].cat.categories)
        codes = df["label"].cat.codes.to_numpy()
        flow = pd.read_csv(base / "reports" / "T_class_flow.csv")
        keep_classes = set(flow.loc[~flow["status"].str.startswith(("INVALID", "EXCLUDED")), "class"])
        rng = np.random.default_rng(C.WORKSET_SEED)
        parts = []
        for k in sorted(keep_classes):
            members = np.flatnonzero(good & (codes == cats.index(k)))
            if len(members) > spec["cap"]:
                members = np.sort(rng.choice(members, size=spec["cap"], replace=False))
            parts.append(members)
        ix = np.sort(np.concatenate(parts))
        ws = pd.DataFrame({"row_id": rid[ix], "label": np.asarray(cats, dtype=object)[codes[ix]], "ambiguous": False})
        if spec["kind"] == "ciciot":
            c8 = df["cat8"]
            ws["cat8"] = np.asarray(c8.cat.categories, dtype=object)[c8.cat.codes.to_numpy()[ix]]
        del df, rid, good, codes
        save_parquet(ws.sort_values("row_id").reset_index(drop=True), root / "workset" / "workset_ids.parquet")
        sch = dict(schema)
        sch["dataset"] = naive_name(name)
        sch["naive_protocol"] = True
        save_json(sch, root / "schema.json")
        st.mark("select", {"rows": int(len(ws))})
        log.info(f"[naive] {name}: {len(ws):,} rows selected without deduplication")
    sources = discover_sources(schema.get("dataset_path") or _recorded_path(schema))
    if not st.done("pass2"):
        if not run_pass2(spec, root, schema, sources, log):
            return "interrupted"
        st.mark("pass2")
    if not st.done("assemble"):
        assemble(spec, root, schema, log, audit_root=base)
        st.mark("assemble")
    if not st.done("splits"):
        make_splits(spec, root, schema, log, allow_duplicates=True)
        st.mark("splits")
        shutil.rmtree(root / "extract", ignore_errors=True)       # parts no longer needed
    return "complete"


def _recorded_path(schema):
    """Dataset path recorded at Stage 4 (single file / zip, or the common folder of many CSV parts)."""
    import os
    src = schema["sources"][0]
    if src["member"] or len(schema["sources"]) == 1:
        return src["path"]
    return os.path.commonpath([s["path"] for s in schema["sources"]])


def run_naive_control(datasets=None, models=None, device=None):
    """Build the naive working sets (Stage-4-like) and train LightGBM / MLP-D on splits 0-2."""
    from .hpo import best_params
    from .models import get_device
    from .runner import execute
    device = device or get_device()
    log = get_logger("naive", C.PROJECT_ROOT / "logs" / "naive.log")
    datasets = datasets or list(C.RUN_ORDER)
    models = [m for m in NAIVE_MODELS if m in (models or NAIVE_MODELS)]
    counts = {}
    for name in datasets:
        if build_naive_workset(name, log) != "complete":
            counts[name] = "interrupted"
            continue
        for seed in NAIVE_SEEDS:
            for m in models:
                p = best_params(name, "label", m)
                if p is None:
                    log.warning(f"[naive] {name}/{m}: no tuned hyperparameters yet (run Stage 6 phase A first)")
                    continue
                st = execute(naive_name(name), "label", "main", m, "none", seed, p, device, log)
                counts[st] = counts.get(st, 0) + 1
    return counts

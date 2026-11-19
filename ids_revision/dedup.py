"""Stage 4.3: integrity aggregation, exact-duplicate and ambiguous-label analysis, per-class capping.

Policy (v0.5, revised after the v0.4 audit and approved by the authors):
 1. Rows with any missing / infinite / non-numeric candidate feature, or an empty label, are removed.
 2. Rows are grouped by their 128-bit fingerprint in feature space B.
    - Exact duplicates = same feature vector AND same label: one copy (smallest row_id) is kept.
    - Ambiguous vectors = the same feature vector occurs with more than one label. One copy per label is
      KEPT and flagged `ambiguous`. (v0.4 removed them, which deleted up to 31 % of CICIoT2023 and
      selectively discarded the hardest cases, e.g. DDoS vs DoS floods; that would inflate performance.)
      Evaluation reports results on the full test set and on its unambiguous subset.
 3. Classes with fewer than MIN_CLASS_ROWS_HARD unique rows are excluded from the multiclass task (reported).
 4. Each class is capped at `cap` rows by seeded uniform sampling; smaller classes are kept whole.
Deduplicating the whole dataset BEFORE any split guarantees no exact duplicate can occur across train/val/test.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .taxonomy import MISSING_LABEL
from .utils import load_json, save_csv, save_json, save_parquet


def _part_files(root):
    files = sorted((Path(root) / "audit" / "parts").glob("f*_c*.parquet"))
    if not files:
        raise RuntimeError("No pass-1 parts found; run pass 1 first.")
    return files


def load_parts(root, columns):
    """Load label/flag columns from all parts; string columns are converted to categoricals
    part by part (avoids tens of millions of Python string objects)."""
    from pandas.api.types import union_categoricals
    pieces = {c: [] for c in columns}
    for f in _part_files(root):
        d = pd.read_parquet(f, columns=columns)
        for c in columns:
            pieces[c].append(d[c].astype("category") if c in ("label", "cat8") else d[c].to_numpy())
    out = {}
    for c in columns:
        if c in ("label", "cat8"):
            out[c] = pd.Series(union_categoricals(pieces[c], sort_categories=True))
        else:
            out[c] = np.concatenate(pieces[c])
        pieces[c] = None
    return pd.DataFrame(out)


def load_array(root, col, n, dtype):
    """Read one column from all parts into a preallocated array (no concatenation copies)."""
    import pyarrow.parquet as pq
    out = np.empty(n, dtype)
    i = 0
    for f in _part_files(root):
        a = pq.read_table(f, columns=[col]).column(0).to_numpy()
        out[i:i + len(a)] = a
        i += len(a)
    if i != n:
        raise RuntimeError(f"Column {col}: read {i} values, expected {n}")
    return out


def group_fingerprints(h1, h2, lab, rid, want_gid=False):
    """Sort-based exact grouping on a 128-bit fingerprint; memory-light for tens of millions of rows.
    Returns, in ORIGINAL row order:
      first_xl  - first row (smallest row_id) of each (feature vector, label) pair -> the kept copy
      in_conf   - the feature vector occurs with more than one label (ambiguous)
      gid       - optional feature-vector group id."""
    n = len(h1)
    order = np.lexsort((rid, lab, h2, h1))
    new = np.empty(n, bool)
    new[0] = True
    a = h1[order]
    new[1:] = a[1:] != a[:-1]
    del a
    b = h2[order]
    new[1:] |= b[1:] != b[:-1]
    del b
    gid = (np.cumsum(new) - 1).astype(np.int64)
    l = lab[order]
    change = np.zeros(n, bool)
    change[1:] = (~new[1:]) & (l[1:] != l[:-1])
    del l
    conflict_g = np.zeros(gid[-1] + 1, bool)
    conflict_g[gid[change]] = True
    first_xl = np.empty(n, bool)
    in_conf = np.empty(n, bool)
    first_xl[order] = new | change
    in_conf[order] = conflict_g[gid]
    gid_orig = None
    if want_gid:
        gid_orig = np.empty(n, np.int64)
        gid_orig[order] = gid
    del order, gid, new, change, conflict_g
    return first_xl, in_conf, gid_orig


def _per_class(mask, codes, k):
    return np.bincount(codes[mask], minlength=k)


def run_dedup(spec, root, schema, logger):
    import gc
    root = Path(root)
    rep = root / "reports"
    df = load_parts(root, ["label", "bad"] + (["cat8"] if spec["kind"] == "ciciot" else []))
    n_raw = len(df)
    classes = list(df["label"].cat.categories)
    K = len(classes)
    codes = df["label"].cat.codes.to_numpy().astype(np.int16)
    rid = load_array(root, "row_id", n_raw, np.int64)
    if len(np.unique(rid)) != n_raw:
        raise RuntimeError("Duplicate row_id values found - a chunk was processed twice. Investigate before continuing.")
    logger.info(f"[dedup] {n_raw:,} raw rows, {K} classes")

    # ---- integrity aggregation
    raw_counts = np.bincount(codes, minlength=K)
    bad = df["bad"].to_numpy()
    bad_counts = _per_class(bad, codes, K)
    infos = [load_json(p) for p in sorted((root / "audit" / "chunkinfo").glob("*.json"))]
    bin_mis = sum(int(i["binary_mismatch"]) for i in infos if i.get("binary_mismatch") is not None) \
        if schema["binary_col"] else None
    cs = pd.concat([pd.read_parquet(p) for p in sorted((root / "audit" / "colstats").glob("*.parquet"))])
    col = cs.groupby("feature", sort=False).agg(
        n_finite=("n_finite", "sum"), min=("min", "min"), max=("max", "max"), sum=("sum", "sum"),
        n_zero=("n_zero", "sum"), n_negative=("n_negative", "sum"), n_nan=("n_nan", "sum"),
        n_inf=("n_inf", "sum"), n_nonnumeric=("n_nonnumeric", "sum")).reset_index()
    col["mean_full"] = col["sum"] / col["n_finite"].replace(0, np.nan)
    col["pct_zero_full"] = 100 * col["n_zero"] / n_raw
    col = col.drop(columns="sum")
    save_csv(col, rep / "T_full_feature_integrity.csv")

    # ---- restrict to valid rows once
    good = ~bad
    idx_good = np.flatnonzero(good)
    c_good = codes[good]
    r_good = rid[good]

    def hashes(space):
        return (load_array(root, f"h{space}1", n_raw, np.uint64)[good],
                load_array(root, f"h{space}2", n_raw, np.uint64)[good])

    # ---- duplicates in space B (policy space)
    h1, h2 = hashes("B")
    first, conf, gid = group_fingerprints(h1, h2, c_good, r_good, want_gid=True)
    del h1, h2
    gc.collect()
    keep_good = first
    dup_good = ~first
    dup_counts = np.bincount(c_good[dup_good], minlength=K)
    kept_counts = np.bincount(c_good[keep_good], minlength=K)
    amb_counts = np.bincount(c_good[keep_good & conf], minlength=K)     # kept rows whose vector is ambiguous
    amb_full = np.zeros(n_raw, bool)
    amb_full[idx_good] = conf

    # conflicting label combinations (vectorised: one bit per class)
    if conf.any():
        g = gid[conf & keep_good]
        bits = np.left_shift(np.int64(1), c_good[conf & keep_good].astype(np.int64))
        o = np.argsort(g, kind="stable")
        g, bits = g[o], bits[o]
        starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
        masks = np.bitwise_or.reduceat(bits, starts)
        sizes = np.diff(np.r_[starts, len(g)])
        names = {m: " | ".join(classes[k] for k in range(K) if m >> k & 1) for m in np.unique(masks)}
        conf_tab = pd.DataFrame({"labels": [names[m] for m in masks], "rows": sizes}).groupby("labels").agg(
            vectors=("rows", "size"), unique_rows_kept=("rows", "sum")).sort_values(
            "unique_rows_kept", ascending=False).reset_index()
    else:
        conf_tab = pd.DataFrame(columns=["labels", "vectors", "unique_rows_kept"])
    save_csv(conf_tab, rep / "T_ambiguous_vectors.csv")
    del gid, first, dup_good
    gc.collect()

    # ---- diagnostic duplicate rates in spaces A and C (not used for removal)
    def dup_rate(space):
        a1, a2 = hashes(space)
        f, cf, _ = group_fingerprints(a1, a2, c_good, r_good)
        del a1, a2
        out = np.bincount(c_good[~f], minlength=K), np.bincount(c_good[f & cf], minlength=K)
        del f, cf
        gc.collect()
        return out
    dupA, confA = dup_rate("A")
    dupC, confC = dup_rate("C")

    # ---- class eligibility and capping
    rng = np.random.default_rng(C.WORKSET_SEED)
    kept_idx = idx_good[keep_good]
    kept_codes = codes[kept_idx]
    ws_parts, ws_counts, excluded = [], np.zeros(K, np.int64), []
    for k in range(K):
        if classes[k] == MISSING_LABEL:      # invalid rows, already removed above; not a class
            continue
        members = kept_idx[kept_codes == k]
        if len(members) < C.MIN_CLASS_ROWS_HARD:
            excluded.append(classes[k])
            continue
        if len(members) > spec["cap"]:
            members = np.sort(rng.choice(members, size=spec["cap"], replace=False))
        ws_parts.append(members)
        ws_counts[k] = len(members)
    ws_idx = np.sort(np.concatenate(ws_parts))
    ws = pd.DataFrame({"row_id": rid[ws_idx], "label": np.asarray(df["label"].to_numpy()[ws_idx]).astype(str),
                       "ambiguous": amb_full[ws_idx]})
    if spec["kind"] == "ciciot":
        ws["cat8"] = df["cat8"].to_numpy()[ws_idx].astype(str)
    ws = ws.sort_values("row_id").reset_index(drop=True)
    save_parquet(ws, root / "workset" / "workset_ids.parquet")

    # ---- class flow table (every count measured from the files)
    exp = spec.get("expected_counts") or {}
    tab = pd.DataFrame({
        "class": classes,
        "raw_rows": raw_counts,
        "repository_reported": [exp.get(c, np.nan) for c in classes],
        "removed_missing_inf": bad_counts,
        "removed_exact_duplicates": dup_counts,
        "unique_rows": kept_counts,
        "ambiguous_unique_rows": amb_counts,
        "working_set_rows": ws_counts,
        "working_set_ambiguous": np.bincount(codes[ws_idx][amb_full[ws_idx]], minlength=K),
        "dup_rows_spaceA_diag": dupA,
        "dup_rows_spaceC_diag": dupC,
        "ambiguous_rows_spaceC_diag": confC,
    })
    tab["raw_minus_reported"] = tab["raw_rows"] - tab["repository_reported"]
    tab["pct_of_raw_total"] = 100 * tab["raw_rows"] / n_raw
    tab["pct_of_unique_total"] = 100 * tab["unique_rows"] / max(tab["unique_rows"].sum(), 1)
    tab["pct_of_working_set"] = 100 * tab["working_set_rows"] / max(tab["working_set_rows"].sum(), 1)
    tab["duplicate_rate_pct"] = 100 * tab["removed_exact_duplicates"] / tab["raw_rows"].clip(lower=1)
    tab["status"] = np.where(tab["class"] == MISSING_LABEL, "INVALID(missing label)",
                    np.where(tab["class"].isin(excluded), "EXCLUDED(<hard min)",
                             np.where(tab["unique_rows"] < C.MIN_CLASS_ROWS_WARN, "FRAGILE(<warn min)", "ok")))
    missing_expected = [c for c in exp if c not in classes]
    valid_cls = np.array([c != MISSING_LABEL for c in classes])
    tab = tab.sort_values("raw_rows", ascending=False).reset_index(drop=True)
    save_csv(tab, rep / "T_class_flow.csv")

    if spec["kind"] == "ciciot":
        cat = df.loc[ws_idx, ["cat8"]].assign(n=1).groupby("cat8")["n"].sum()
        raw_cat = df.groupby("cat8", observed=True).size()
        save_csv(pd.DataFrame({"category": raw_cat.index, "raw_rows": raw_cat.values,
                               "working_set_rows": cat.reindex(raw_cat.index).fillna(0).astype(int).values}),
                 rep / "T_ciciot_category8.csv")

    summary = dict(
        n_raw_rows=int(n_raw), repository_total_reported=spec.get("expected_total_reported"),
        repository_class_sum=int(sum(exp.values())) if exp else None,
        n_classes_raw=K, classes_missing_vs_repository=missing_expected,
        n_bad_rows=int(bad.sum()), n_exact_duplicates_removed=int(dup_counts.sum()),
        n_ambiguous_unique_rows=int(amb_counts.sum()),
        n_ambiguous_vectors=int(conf_tab["vectors"].sum()) if len(conf_tab) else 0,
        n_working_set_ambiguous=int(amb_full[ws_idx].sum()),
        n_unique_rows=int(kept_counts.sum()), n_working_set=int(len(ws)),
        excluded_classes=excluded, fragile_classes=tab.loc[tab.status.str.startswith("FRAGILE"), "class"].tolist(),
        binary_label_mismatches=bin_mis,
        n_missing_label_rows=int(raw_counts[classes.index(MISSING_LABEL)]) if MISSING_LABEL in classes else 0,
        imbalance_ratio_raw=float(raw_counts[valid_cls].max() / max(raw_counts[valid_cls].min(), 1)),
        imbalance_ratio_unique=float(kept_counts.max() / max(kept_counts[kept_counts > 0].min(), 1)),
        imbalance_ratio_working=float(ws_counts.max() / max(ws_counts[ws_counts > 0].min(), 1)),
        cap=spec["cap"], workset_seed=C.WORKSET_SEED,
    )
    save_json(summary, rep / "dedup_summary.json")
    logger.info(f"[dedup] bad={summary['n_bad_rows']:,} dup={summary['n_exact_duplicates_removed']:,} "
                f"ambiguous={summary['n_ambiguous_unique_rows']:,} unique={summary['n_unique_rows']:,} "
                f"working={summary['n_working_set']:,} excluded={excluded}")
    return summary

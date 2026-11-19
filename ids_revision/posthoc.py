"""Post-hoc analyses computed from saved predictions only (no retraining).

1. Natural-distribution metrics: the working sets are class-capped, so test-set class proportions differ from
   the real traffic mix. Each test flow is re-weighted by w = p_natural(class) / p_test(class); accuracy,
   precision and F1 are then those expected under the natural mix. Recall-type metrics (per-class recall,
   balanced accuracy, benign FPR, attack FNR) are unaffected by re-weighting. Two reference mixes:
   'unique' = deduplicated class distribution (primary), 'raw' = raw distribution including duplicates.
2. Common novel subset for the shortcut ablation: test flows that have no exact copy among the training flows
   under EVERY feature variant of that dataset, so all variants are compared on the same flows.
3. Naive-protocol control vs the deduplicated protocol.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from . import config as C
from .metrics import benign_index, compute_metrics
from .preprocess import VARIANTS, load_workset, sanitize, variant_columns
from .splits import load_split
from .taxonomy import ciciot_category
from .utils import ensure_dir, labels_from_confusion, load_json, save_csv


def _warn_missing(d):
    print(f"WARNING: preds.npz missing in {d}; skipped here. Run the Repair cell.")


def natural_prior(name, task, classes, basis="unique"):
    flow = pd.read_csv(C.PROJECT_ROOT / "datasets" / name / "reports" / "T_class_flow.csv")
    col = "unique_rows" if basis == "unique" else "raw_rows"
    flow = flow[flow["working_set_rows"] > 0]
    if task == "cat8":
        flow = flow.assign(cat=flow["class"].map(ciciot_category)).groupby("cat")[col].sum()
    else:
        flow = flow.set_index("class")[col]
    p = flow.reindex(classes).fillna(0).to_numpy(dtype=float)
    return p / p.sum()


def reweighted_metrics(y, yp, classes, prior):
    K = len(classes)
    test_p = np.bincount(y, minlength=K) / len(y)
    w_cls = np.where(test_p > 0, prior / np.maximum(test_p, 1e-12), 0.0)
    w = w_cls[y]
    present = np.unique(y)
    out = {"accuracy": accuracy_score(y, yp, sample_weight=w)}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y, yp, labels=present, average=avg, sample_weight=w,
                                                     zero_division=0)
        out[f"{avg}_precision"], out[f"{avg}_f1"] = p, f
    b = benign_index(classes)
    if b is not None:
        pred_att = yp != b
        out["attack_precision"] = float(np.sum(w[pred_att & (y != b)]) / max(np.sum(w[pred_att]), 1e-12))
        pred_ben = yp == b
        out["benign_precision"] = float(np.sum(w[pred_ben & (y == b)]) / max(np.sum(w[pred_ben]), 1e-12))
    return out


def _run_dirs(dataset_glob="*"):
    root = C.PROJECT_ROOT / "results"
    return sorted(p.parent for p in root.glob(f"{dataset_glob}/*/*/*/s*/DONE")) if root.exists() else []


def table_natural_distribution():
    rows = []
    for d in _run_dirs():
        cfg = load_json(d / "config.json")
        if cfg["variant"] != "main" or cfg["tag"] or cfg["dataset"].endswith("__naive"):
            continue
        if (d / "preds.npz").exists():
            z = np.load(d / "preds.npz")
            y, yp = z["y_true"].astype(int), z["y_pred"].astype(int)
        elif (d / "PREDS_LOST.txt").exists():           # order-free: the confusion matrix is enough
            y, yp = labels_from_confusion(d / "confusion.csv")
        else:
            _warn_missing(d)
            continue
        for basis in ("unique", "raw"):
            m = reweighted_metrics(y, yp, cfg["classes"], natural_prior(cfg["dataset"], cfg["task"], cfg["classes"], basis))
            rows.append({k: cfg[k] for k in ("dataset", "task", "model", "imbalance", "seed")} | {"prior": basis, **m})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    save_csv(df, C.PROJECT_ROOT / "results" / "posthoc_natural_distribution_runs.csv")
    return df


def common_novel_mask(name, seed):
    cache = ensure_dir(C.PROJECT_ROOT / "datasets" / name / "posthoc") / f"common_novel_s{seed}.npy"
    if cache.exists():
        return np.load(cache)
    feats, schema = load_workset(name)
    tr, _, te = load_split(C.PROJECT_ROOT / "datasets" / name, seed)
    mask = np.ones(len(te), bool)
    for v in VARIANTS[schema["kind"]]:
        X = sanitize(feats[variant_columns(schema, v)]) + 0.0
        h = pd.util.hash_pandas_object(X, index=False).to_numpy()
        mask &= ~np.isin(h[te], h[tr])
    np.save(cache, mask)
    return mask


def table_ablation_common_novel():
    rows = []
    for d in _run_dirs():
        cfg = load_json(d / "config.json")
        if cfg["tag"] or cfg["task"] != "label" or cfg["imbalance"] != "none" or cfg["seed"] not in (0, 1, 2) \
                or cfg["model"] not in ("lgbm", "mlp_d") or cfg["dataset"].endswith("__naive"):
            continue
        m = common_novel_mask(cfg["dataset"], cfg["seed"])
        if not (d / "preds.npz").exists():
            _warn_missing(d)
            continue
        z = np.load(d / "preds.npz")
        y, yp = z["y_true"].astype(int), z["y_pred"].astype(int)
        r = compute_metrics(y[m], yp[m], cfg["classes"])[0]
        rows.append({k: cfg[k] for k in ("dataset", "model", "variant", "seed")} |
                    {"n_common_novel": int(m.sum()), "macro_f1_common_novel": r.get("macro_f1"),
                     "accuracy_common_novel": r.get("accuracy")})
    df = pd.DataFrame(rows)
    if len(df):
        save_csv(df, C.PROJECT_ROOT / "results" / "posthoc_ablation_common_novel_runs.csv")
    return df


def table_naive_vs_dedup():
    rows = []
    for d in _run_dirs("*__naive"):
        cfg = load_json(d / "config.json")
        met = load_json(d / "metrics.json")
        base = cfg["dataset"][:-len("__naive")]
        ref = C.PROJECT_ROOT / "results" / base / "label" / "main" / f"{cfg['model']}__none" / f"s{cfg['seed']}" / "metrics.json"
        refm = load_json(ref)
        if not (d / "preds.npz").exists():
            _warn_missing(d)
            continue
        z = np.load(d / "preds.npz")
        y, yp = z["y_true"].astype(int), z["y_pred"].astype(int)
        nov = met["novel"]
        rows.append({"dataset": base, "model": cfg["model"], "seed": cfg["seed"],
                     "naive_full_macro_f1": met["full"]["macro_f1"], "naive_full_accuracy": met["full"]["accuracy"],
                     "naive_novel_macro_f1": nov.get("macro_f1"), "naive_test_share_with_exact_copy_in_train":
                         1 - cfg["n_test_novel"] / cfg["n_test"],
                     "dedup_full_macro_f1": refm["full"]["macro_f1"] if refm else np.nan,
                     "dedup_full_accuracy": refm["full"]["accuracy"] if refm else np.nan})
    df = pd.DataFrame(rows)
    if len(df):
        df["inflation_macro_f1"] = df["naive_full_macro_f1"] - df["dedup_full_macro_f1"]
        save_csv(df, C.PROJECT_ROOT / "results" / "posthoc_naive_vs_dedup_runs.csv")
    return df


def table_naive_decomposition():
    """Split each naive test set by its relation to the naive training set (main-variant raw features):
       same_label_copy  - an exact copy with the SAME label exists in training (memorisable)
       other_label_copy - exact copies exist in training but only with OTHER labels (irreducible error)
       novel            - no exact copy in training.
    Reports flow share, accuracy and macro-F1 per group, plus recall of the smallest class per group."""
    rows = []
    for d in _run_dirs("*__naive"):
        cfg = load_json(d / "config.json")
        name = cfg["dataset"]
        feats, schema = load_workset(name)
        tr, _, te = load_split(C.PROJECT_ROOT / "datasets" / name, cfg["seed"])
        X = sanitize(feats[variant_columns(schema, "main")]) + 0.0
        h = pd.util.hash_pandas_object(X, index=False).to_numpy()
        lab = feats["label"].astype(str).to_numpy()
        hl = pd.util.hash_pandas_object(pd.DataFrame({"h": h, "l": lab}), index=False).to_numpy()
        same = np.isin(hl[te], hl[tr])
        anyc = np.isin(h[te], h[tr])
        groups = {"same_label_copy": same, "other_label_copy": anyc & ~same, "novel": ~anyc}
        if not (d / "preds.npz").exists():
            _warn_missing(d)
            continue
        z = np.load(d / "preds.npz")
        if not np.array_equal(z["idx_te"], te.astype(np.int32)):
            raise RuntimeError(f"{d}: saved test indices do not match split")
        y, yp = z["y_true"].astype(int), z["y_pred"].astype(int)
        rare = int(np.argmin(np.bincount(y, minlength=len(cfg["classes"]))
                             + (np.bincount(y, minlength=len(cfg["classes"])) == 0) * 10 ** 9))
        for gname, m in groups.items():
            r = compute_metrics(y[m], yp[m], cfg["classes"])[0] if m.any() else {}
            rm = m & (y == rare)
            rows.append({"dataset": name[:-len("__naive")], "model": cfg["model"], "seed": cfg["seed"], "group": gname,
                         "share_of_test": float(m.mean()), "accuracy": r.get("accuracy"), "macro_f1": r.get("macro_f1"),
                         "rarest_class": cfg["classes"][rare], "rarest_class_n": int(rm.sum()),
                         "rarest_class_recall": float(np.mean(yp[rm] == rare)) if rm.any() else np.nan})
    df = pd.DataFrame(rows)
    if len(df):
        save_csv(df, C.PROJECT_ROOT / "results" / "posthoc_naive_decomposition_runs.csv")
    return df


STAGE7_STRATS = ("none", "weighted", "focal", "ros", "smote", "bsmote", "smotenc")


def table_imbalance_runs(n_rare=3):
    """Per Stage 7 run: overall metrics plus mean precision/recall/F1 of the n_rare rarest classes (by test support),
    and the paired change against 'none' on the same split."""
    rows = []
    for d in _run_dirs():
        cfg = load_json(d / "config.json")
        if cfg["tag"] or cfg["variant"] != "main" or cfg["task"] != "label" or cfg["model"] not in ("lgbm", "mlp_d") \
                or cfg["imbalance"] not in STAGE7_STRATS or cfg["dataset"].endswith("__naive"):
            continue
        met = load_json(d / "metrics.json")["full"]
        pc = pd.read_csv(d / "per_class.csv")
        pc = pc[pc.subset == "full"].sort_values("support").head(n_rare)
        rs = cfg.get("resampling", {})
        rows.append({k: cfg[k] for k in ("dataset", "model", "imbalance", "seed")} | {
            "macro_f1": met["macro_f1"], "weighted_f1": met["weighted_f1"], "balanced_accuracy": met["balanced_accuracy"],
            "benign_FPR": met.get("binary_FPR"), "attack_FNR": met.get("binary_FNR"),
            "rare_classes": ";".join(pc["class"]), "rare_recall": pc["recall"].mean(),
            "rare_precision": pc["precision"].mean(), "rare_f1": pc["f1"].mean(),
            "n_synthetic": rs.get("n_synthetic", 0),
            "synthetic_invalid_share": (rs.get("synthetic_validity") or {}).get("any_block_invalid"),
            "train_seconds": cfg.get("train_seconds")})
    df = pd.DataFrame(rows)
    if len(df):
        base = df[df.imbalance == "none"][["dataset", "model", "seed", "macro_f1", "rare_recall", "benign_FPR"]]
        df = df.merge(base, on=["dataset", "model", "seed"], how="left", suffixes=("", "_none"))
        for c in ("macro_f1", "rare_recall", "benign_FPR"):
            df[f"delta_{c}"] = df[c] - df[f"{c}_none"]
        save_csv(df, C.PROJECT_ROOT / "results" / "posthoc_imbalance_runs.csv")
    return df


def table_synthetic_overlap():
    rows = []
    for d in _run_dirs():
        p = d / "synthetic_overlap.json"
        if not p.exists():
            continue
        cfg = load_json(d / "config.json")
        for cls, v in load_json(p).items():
            rows.append({"dataset": cfg["dataset"], "model": cfg["model"], "strategy": cfg["imbalance"],
                         "seed": cfg["seed"], "class": cls, **v})
    df = pd.DataFrame(rows)
    if len(df):
        save_csv(df, C.PROJECT_ROOT / "results" / "posthoc_synthetic_overlap.csv")
    return df

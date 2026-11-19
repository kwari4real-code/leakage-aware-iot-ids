"""Find and repair run folders whose files did not all reach Google Drive.

A run folder is complete when it holds DONE, config.json, metrics.json, preds.npz, per_class.csv and confusion.csv.
Repair order for a folder with a missing preds.npz:
  1. a leftover temporary file from an interrupted rename (.preds.npz.npz / .preds.npz.tmp*) is moved into place
     if it loads and matches metrics.json;
  2. otherwise predictions are regenerated from the saved model on the same frozen test split, and written only if
     the recomputed test metrics equal metrics.json exactly (no retraining, so nothing in the run changes);
  3. otherwise (no usable model file, e.g. Random Forest, or a mismatch) the folder is moved to
     results_quarantine/ so that re-running its stage cell trains it again.
"""
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .utils import load_json, save_csv, save_npz  # noqa: F401

PREDS_LOST = "PREDS_LOST.txt"
REQUIRED = ("config.json", "metrics.json", "preds.npz", "per_class.csv", "confusion.csv")
CHECK_KEYS = ("macro_f1", "accuracy", "weighted_f1")


def _results():
    return C.PROJECT_ROOT / "results"


def scan_runs():
    """One row per finished run (DONE present) with at least one required file missing."""
    rows = []
    for done in _results().rglob("DONE"):
        d = done.parent
        need = [f for f in REQUIRED if not (f == "preds.npz" and (d / PREDS_LOST).exists())]
        missing = [f for f in need if not (d / f).exists()]
        if missing:
            rows.append({"run": str(d.relative_to(_results())), "missing": ", ".join(missing)})
    return pd.DataFrame(rows, columns=["run", "missing"])


def _matches(y, yp, classes, met, tol=1e-9):
    from .metrics import compute_metrics
    r = compute_metrics(y, yp, classes)[0]
    return all(abs(r[k] - met["full"][k]) <= tol for k in CHECK_KEYS if k in met["full"])


def _try_temp(d, met, cfg):
    for t in sorted(list(d.glob(".preds.npz*")) + list(d.glob(".preds.tmp*"))):
        try:
            with np.load(t) as z:
                ok = _matches(z["y_true"].astype(int), z["y_pred"].astype(int), cfg["classes"], met)
            if ok:
                os.replace(t, d / "preds.npz")
                return True
        except Exception:
            continue
    return False


def _load_proba_fn(d, cfg):
    model, K = cfg["model"], len(cfg["classes"])
    if model == "lgbm" and ((d / "model_lgbm.txt").exists() or (d / "model_lgbm.txt.gz").exists()):
        b = load_lgbm(d)
        return lambda X: b.predict(X)
    if model == "xgb" and (d / "model_xgb.json").exists():
        import xgboost as xgb
        m = xgb.XGBClassifier()
        m.load_model(str(d / "model_xgb.json"))
        return lambda X: m.predict_proba(X)
    if model in ("lr", "dt") and (d / "model.pkl").exists():
        import pickle
        with open(d / "model.pkl", "rb") as f:
            m = pickle.load(f)
        return lambda X: m.predict_proba(X)
    if model.startswith("f8_") and (d / "model.pt").exists():
        import torch
        from .models import build_custom_mlp, parse_f8, predict_mlp
        _, bn, do = parse_f8(model)
        net = build_custom_mlp(cfg["info"]["hidden"], bool(bn), cfg["params"]["dropout"] if do else 0.0,
                               int(cfg["n_features"]), K)
        net.load_state_dict(torch.load(d / "model.pt", map_location="cpu"))
        return lambda X: predict_mlp(net, X, "cpu")
    if model.startswith("mlp") and (d / "model.pt").exists():
        import torch
        from .models import _build_mlp, predict_mlp
        net, _ = _build_mlp(model, int(cfg["n_features"]), K, cfg["params"].get("dropout", 0.0))
        net.load_state_dict(torch.load(d / "model.pt", map_location="cpu"))
        return lambda X: predict_mlp(net, X, "cpu")
    return None


def _regenerate(d, cfg, met):
    from .metrics import evaluate_subsets
    from .runner import KEEP_PROBA, get_data
    fn = _load_proba_fn(d, cfg)
    if fn is None:
        return False, "no loadable model file"
    data = get_data(cfg["dataset"], cfg["task"], cfg["variant"], cfg["seed"])
    if len(data["yte"]) != cfg["n_test"]:
        return False, "test size differs from config"
    P = np.asarray(fn(data["Xte"]))
    yp = P.argmax(1)
    if not _matches(data["yte"], yp, cfg["classes"], met):
        return False, "regenerated predictions do not reproduce metrics.json"
    arrays = dict(idx_te=data["idx_te"].astype(np.int32), y_true=data["yte"].astype(np.int16),
                  y_pred=yp.astype(np.int16))
    if cfg["model"] in KEEP_PROBA:
        arrays["proba"] = P.astype(np.float16)
    save_npz(d / "preds.npz", **arrays)
    if not (d / "per_class.csv").exists() or not (d / "confusion.csv").exists():
        masks = {"unambiguous": ~data["amb_te"], "novel": data["novel_te"]}
        _, tabs, cm = evaluate_subsets(data["yte"], yp, cfg["classes"], None, masks)
        save_csv(pd.DataFrame(cm, index=cfg["classes"], columns=cfg["classes"]), d / "confusion.csv", index=True)
        save_csv(pd.concat([t.assign(subset=k) for k, t in tabs.items()], ignore_index=True), d / "per_class.csv")
    return True, "regenerated from saved model (metrics reproduced exactly)"


def _quarantine(d, why):
    dest = C.PROJECT_ROOT / "results_quarantine" / f"{d.relative_to(_results())}_{time.strftime('%Y%m%d-%H%M%S')}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(d), str(dest))
    (dest / "QUARANTINE_REASON.txt").write_text(why)
    return str(dest.relative_to(C.PROJECT_ROOT))


def repair_runs(dry_run=False):
    """Scan, repair what can be repaired without retraining, quarantine the rest. Returns a report table."""
    bad = scan_runs()
    out = []
    for rel, missing in bad.itertuples(index=False):
        d = _results() / rel
        cfg, met = load_json(d / "config.json"), load_json(d / "metrics.json")
        if dry_run:
            out.append({"run": rel, "missing": missing, "action": "(dry run)"})
            continue
        if cfg is None or met is None:
            out.append({"run": rel, "missing": missing, "action": "quarantined -> retrain: " +
                        _quarantine(d, "config.json or metrics.json missing")})
            continue
        if "preds.npz" in missing and _try_temp(d, met, cfg):
            action = "recovered temporary file"
        else:
            try:
                ok, why = _regenerate(d, cfg, met)
            except Exception as e:
                ok, why = False, f"regeneration error: {e}"
            action = why if ok else "quarantined -> retrain (" + why + "): " + _quarantine(d, why)
        out.append({"run": rel, "missing": missing, "action": action})
    rep = pd.DataFrame(out, columns=["run", "missing", "action"])
    n_q = int(rep.action.str.startswith("quarantined").sum()) if len(rep) else 0
    print(f"{len(bad)} incomplete run folder(s); {len(rep) - n_q if not dry_run else 0} repaired; "
          f"{n_q} quarantined (re-run their stage cell to retrain them).")
    return rep


def load_lgbm(d):
    import gzip

    import lightgbm as lgb
    d = Path(d)
    if (d / "model_lgbm.txt.gz").exists():
        with gzip.open(d / "model_lgbm.txt.gz", "rt") as f:
            return lgb.Booster(model_str=f.read())
    return lgb.Booster(model_file=str(d / "model_lgbm.txt"))


# ------------------------------------------------------------------ runs whose predictions file was lost
def restore_quarantined(include_naive=False):
    """Move quarantined runs back when their metrics are intact and only the per-flow predictions (and model) were
    lost: metrics.json, config.json and confusion.csv must exist and the confusion matrix must reproduce the saved
    test metrics exactly. Such runs are marked PREDS_LOST.txt; order-free analyses (all metrics, bootstrap CIs,
    natural-distribution re-weighting, corrected t-tests) use the confusion matrix, and only per-flow analyses
    (McNemar, naive-protocol decomposition) skip them. Naive-protocol runs are left for retraining by default
    because the decomposition table needs per-flow predictions."""
    from .utils import labels_from_confusion
    q = C.PROJECT_ROOT / "results_quarantine"
    rows = []
    if not q.exists():
        return pd.DataFrame(columns=["run", "action"])
    for reason in sorted(q.rglob("QUARANTINE_REASON.txt")):
        src = reason.parent
        rel = src.relative_to(q)
        orig = _results() / rel.parent / rel.name.rsplit("_", 1)[0]
        name = str(orig.relative_to(_results()))
        if (orig / "DONE").exists():
            rows.append({"run": name, "action": "already retrained (quarantined copy can be purged)"})
            continue
        if "__naive" in name and not include_naive:
            rows.append({"run": name, "action": "left for retraining (re-run cell 6-N)"})
            continue
        cfg, met = load_json(src / "config.json"), load_json(src / "metrics.json")
        if cfg is None or met is None or not (src / "confusion.csv").exists() or not (src / "DONE").exists():
            rows.append({"run": name, "action": "left for retraining (metrics or confusion matrix missing)"})
            continue
        y, yp = labels_from_confusion(src / "confusion.csv")
        if len(y) != cfg["n_test"] or not _matches(y, yp, cfg["classes"], met):
            rows.append({"run": name, "action": "left for retraining (confusion matrix does not reproduce metrics)"})
            continue
        orig.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(orig))
        (orig / "QUARANTINE_REASON.txt").unlink()
        (orig / PREDS_LOST).write_text(
            "Per-flow predictions (preds.npz) and the model file did not reach Google Drive. metrics.json, "
            "per_class.csv and confusion.csv are intact; the confusion matrix reproduces the saved test metrics "
            f"exactly (checked {time.strftime('%Y-%m-%d %H:%M:%S')}).\n")
        rows.append({"run": name, "action": "restored (metrics verified from confusion matrix; predictions lost)"})
    rep = pd.DataFrame(rows, columns=["run", "action"])
    print(f"restored {int(rep.action.str.startswith('restored').sum())} run(s); "
          f"{int(rep.action.str.startswith('left').sum())} left for retraining")
    return rep


def purge_quarantine():
    """Delete quarantined copies whose run has since been retrained or restored (frees Drive space)."""
    q = C.PROJECT_ROOT / "results_quarantine"
    n = 0
    if q.exists():
        for reason in list(q.rglob("QUARANTINE_REASON.txt")):
            rel = reason.parent.relative_to(q)
            orig = _results() / rel.parent / rel.name.rsplit("_", 1)[0]
            if (orig / "DONE").exists():
                shutil.rmtree(reason.parent)
                n += 1
    print(f"purged {n} quarantined copies")
    return n


def storage_report(top=15):
    """Google Drive quota as seen by Colab, and the largest folders under the project."""
    try:
        du = shutil.disk_usage(C.PROJECT_ROOT)
        print(f"Google Drive: {du.used / 2 ** 30:.1f} GB used of {du.total / 2 ** 30:.1f} GB; "
              f"free {du.free / 2 ** 30:.1f} GB")
    except OSError as e:
        print("disk usage unavailable:", e)
    sizes = {}
    root = C.PROJECT_ROOT
    for dirpath, _, files in os.walk(root):
        rel = Path(dirpath).relative_to(root).parts
        key = "/".join(rel[:3]) if rel and rel[0] in ("results", "datasets") else "/".join(rel[:1]) or "."
        tot = 0
        for f in files:
            try:
                tot += os.path.getsize(os.path.join(dirpath, f))
            except OSError:
                pass
        sizes[key] = sizes.get(key, 0) + tot
    df = pd.DataFrame({"folder": list(sizes), "GB": [v / 2 ** 30 for v in sizes.values()]})
    return df.sort_values("GB", ascending=False).head(top).round(2).reset_index(drop=True)

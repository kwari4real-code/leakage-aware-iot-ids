"""Stage 9B: cross-dataset transfer between the NetFlow-v3 datasets (binary: benign vs attack).

The three NetFlow-v3 datasets share the same feature schema but not the same attack taxonomy, so transfer is
evaluated on the binary task. For each source dataset, split seed and model: the preprocessor is fitted on the
source TRAINING rows only; the model is trained on the source training rows (binary labels) with early stopping
on the source validation rows, using the source's frozen Stage 6 multiclass hyperparameters; it is then evaluated
on the test partition of the same split seed of every NetFlow-v3 dataset (the source itself = in-domain reference).
Target flows are transformed with the source preprocessor (unseen categories/ports map to 'other').
CICIoT2023 is excluded (different feature schema).

Output: results_transfer/<source>/<model>/s<seed>/{config.json, metrics.json, scores_<target>.npz, DONE}
"""
import time
import traceback

import numpy as np
import pandas as pd

from . import config as C
from .hpo import best_params
from .metrics import benign_index
from .models import fit_model, get_device
from .preprocess import load_workset, sanitize
from .runner import get_data
from .splits import load_split
from .utils import ensure_dir, get_logger, load_json, save_csv, save_json, save_npz

NETFLOW = ("NF-UNSW-NB15-v3", "NF-BoT-IoT-v3", "NF-ToN-IoT-v3")
TRANSFER_SEEDS = (0, 1, 2)
TRANSFER_MODELS = ("lgbm", "mlp_d")


def _dir(src, model, seed):
    return C.PROJECT_ROOT / "results_transfer" / src / model / f"s{seed}"


def binary_metrics(y, score, thr=0.5):
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y).astype(int)
    p = (score >= thr).astype(int)
    tp, fp = int(np.sum((p == 1) & (y == 1))), int(np.sum((p == 1) & (y == 0)))
    fn, tn = int(np.sum((p == 0) & (y == 1))), int(np.sum((p == 0) & (y == 0)))
    dr = tp / (tp + fn) if tp + fn else np.nan
    fpr = fp / (fp + tn) if fp + tn else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan
    both = len(np.unique(y)) == 2
    return {"n": int(len(y)), "attack_share": float(y.mean()), "detection_rate": dr, "FPR": fpr,
            "precision": prec, "f1_attack": f1, "balanced_accuracy": (dr + (1 - fpr)) / 2,
            "roc_auc": float(roc_auc_score(y, score)) if both else np.nan,
            "pr_auc": float(average_precision_score(y, score)) if both else np.nan,
            "TP": tp, "FP": fp, "FN": fn, "TN": tn}


def _binary(d):
    b = benign_index(d["classes"])
    out = dict(d)
    out.update(ytr=(d["ytr"] != b).astype(np.int64), yva=(d["yva"] != b).astype(np.int64),
               yte=(d["yte"] != b).astype(np.int64), classes=["Benign", "Attack"])
    return out


def _target_test(target, seed, pp):
    feats, schema = load_workset(target)
    _, _, te = load_split(C.PROJECT_ROOT / "datasets" / target, seed)
    missing = [c for c in pp.columns if c not in feats.columns]
    X = feats.iloc[te].reindex(columns=pp.columns, fill_value=0)
    Xt = pp.transform(sanitize(X))
    lab = feats["label"].astype(str).to_numpy()[te]
    y = np.array([0 if s.lower().startswith("benign") else 1 for s in lab], np.int64)
    return Xt, y, missing


def run_transfer(models=TRANSFER_MODELS, sources=None, seeds=TRANSFER_SEEDS, device=None):
    device = device or get_device()
    log = get_logger("stage9", C.PROJECT_ROOT / "logs" / "stage9.log")
    sets = [s for s in NETFLOW if s in C.RUN_ORDER]
    counts = {}
    for src in sources or sets:
        for seed in seeds:
            for model in models:
                out = _dir(src, model, seed)
                if (out / "DONE").exists():
                    counts["skipped"] = counts.get("skipped", 0) + 1
                    continue
                try:
                    params = best_params(src, "label", model)
                    d = _binary(get_data(src, "label", "main", seed))
                    t0 = time.time()
                    proba, info = fit_model(model, params, d, imb="none", seed=seed, device=device)
                    info.pop("model_object", None)
                    info.pop("history", None)
                    res, cfgt = {}, {}
                    for tgt in sets:
                        if tgt == src:
                            Xt, y, miss = d["Xte"], d["yte"], []
                        else:
                            Xt, y, miss = _target_test(tgt, seed, d["pp"])
                        sc = proba(Xt)[:, 1].astype(np.float32)
                        res[tgt] = binary_metrics(y, sc)
                        cfgt[tgt] = {"missing_columns_filled_with_0": miss}
                        save_npz(out / f"scores_{tgt}.npz", y_true=y.astype(np.int8), score=sc.astype(np.float16))
                    save_json({"source": src, "model": model, "seed": seed, "params": params, "device": device,
                               "n_train": int(len(d["ytr"])), "train_attack_share": float(d["ytr"].mean()),
                               "train_seconds": info.get("train_seconds"), "wall_seconds": time.time() - t0,
                               "targets": cfgt, "info": info, "input_columns": list(d["pp"].columns)},
                              out / "config.json")
                    save_json(res, out / "metrics.json")
                    (out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
                    if (out / "FAILED.txt").exists():
                        (out / "FAILED.txt").unlink()
                    log.info(f"[transfer] {src}/{model}/s{seed}: " + " | ".join(
                        f"{t[3:10]} DR {r['detection_rate']:.3f} FPR {r['FPR']:.3f} AUC {r['roc_auc']:.3f}"
                        for t, r in res.items()))
                    counts["done"] = counts.get("done", 0) + 1
                except Exception:
                    ensure_dir(out)
                    (out / "FAILED.txt").write_text(traceback.format_exc())
                    log.error(f"[transfer] {src}/{model}/s{seed} failed:\n{traceback.format_exc()}")
                    counts["failed"] = counts.get("failed", 0) + 1
    log.info(f"===== Stage 9B transfer: {counts} =====")
    return counts


def transfer_table():
    rows = []
    for p in (C.PROJECT_ROOT / "results_transfer").glob("*/*/s*/metrics.json"):
        cfg, met = load_json(p.parent / "config.json"), load_json(p)
        for tgt, m in met.items():
            rows.append({"source": cfg["source"], "target": tgt, "model": cfg["model"], "seed": cfg["seed"],
                         "in_domain": tgt == cfg["source"], **m})
    df = pd.DataFrame(rows)
    if len(df):
        save_csv(df, ensure_dir(C.PROJECT_ROOT / "reports_stage9") / "T9_transfer_runs.csv")
    return df


def transfer_status():
    rows = [{"source": s, "model": m, "seed": k, "done": (_dir(s, m, k) / "DONE").exists(),
             "failed": (_dir(s, m, k) / "FAILED.txt").exists()}
            for s in NETFLOW if s in C.RUN_ORDER for m in TRANSFER_MODELS for k in TRANSFER_SEEDS]
    df = pd.DataFrame(rows)
    return df.groupby(["source", "model"]).agg(planned=("done", "size"), done=("done", "sum"),
                                              failed=("failed", "sum")).reset_index()

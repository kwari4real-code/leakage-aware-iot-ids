"""Run management: one directory per run, written atomically, skipped once complete.

results/<dataset>/<task>/<variant>/<model>__<imbalance>/s<seed>/
    config.json      everything needed to reproduce the run (params, versions, device, sizes)
    metrics.json     overall metrics on test subsets {full, unambiguous, novel} + validation macro-F1
    per_class.csv    per-class support/TP/FP/FN/P/R/F1 (+ OvR AUCs if probabilities kept) per subset
    confusion.csv    full test confusion matrix (rows = true, columns = predicted)
    preds.npz        test indices, y_true, y_pred (+ float16 probabilities for selected models)
    history.csv      MLP training curve
    model.*          MLP state_dict / LightGBM / XGBoost model (RF not stored: hundreds of MB)
    DONE             written last
"""
import json
import os
import platform
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .metrics import evaluate_subsets
from .models import fit_model
from .preprocess import load_workset, prepare_split, sanitize
from .utils import ensure_dir, env_manifest, load_json, save_csv, save_json, save_npz

KEEP_PROBA = {"lgbm", "mlp_d"}
_ENV = None
_RESAMPLED = {}
MIN_FREE_GB = 3.0


class DriveFullError(BaseException):
    """Raised (not caught by the stage loops) when Google Drive has too little free space to store results."""


def check_free_space(min_gb=None):
    min_gb = MIN_FREE_GB if min_gb is None else min_gb
    try:
        free = shutil.disk_usage(C.PROJECT_ROOT).free / 2 ** 30
    except OSError:
        return None
    if free < min_gb:
        raise DriveFullError(f"Only {free:.1f} GB free on Google Drive (minimum {min_gb} GB). Free up space "
                             f"(see the Storage cell) before continuing; files written now could be lost.")
    return free


def run_dir(dataset, task, variant, model, imb, seed, tag=""):
    name = f"{model}__{imb}" + (f"__{tag}" if tag else "")
    return C.PROJECT_ROOT / "results" / dataset / task / variant / name / f"s{seed}"


def is_done(path):
    return (Path(path) / "DONE").exists()


def novel_mask(d):
    """Test rows with no exact copy (any label) among training rows, in this variant's raw input columns."""
    feats, schema = load_workset(d["dataset"])
    cols = list(d["pp"].columns)
    X = sanitize(feats[cols]) + 0.0
    h = pd.util.hash_pandas_object(X, index=False).to_numpy()
    return ~np.isin(h[d["idx_te"]], h[d["idx_tr"]])


def get_data(dataset, task, variant, seed, cache={}):
    key = (dataset, task, variant, seed)
    if key not in cache:
        cache.clear()
        d = prepare_split(dataset, seed, variant, task, save=False)
        d["novel_te"] = novel_mask(d)
        cache[key] = d
    return cache[key]


def execute(dataset, task, variant, model, imb, seed, params, device, logger, tag="", shuffle_labels=False):
    out = run_dir(dataset, task, variant, model, imb, seed, tag)
    if is_done(out):
        return "skipped"
    check_free_space()
    global _ENV
    _ENV = _ENV or env_manifest()
    d = get_data(dataset, task, variant, seed)
    ytr, d_fit = d["ytr"], d
    if shuffle_labels:
        rng = np.random.default_rng(seed)
        d_fit = dict(d)
        d_fit["yva"] = rng.permutation(d["yva"])     # also shuffled: early stopping must not see true labels
        ytr = rng.permutation(d["ytr"])
    t0 = time.time()
    resample_info, diag, Xfit, fit_imb = None, None, None, imb
    try:
        from .imbalance import RESAMPLERS, overlap_diagnostics, resample
        if imb in RESAMPLERS:                      # Stage 7: oversample the preprocessed training rows only
            key = (dataset, task, variant, seed, imb)
            if _RESAMPLED.get("key") != key:            # same synthetic set reused across Stage 8 configurations
                _RESAMPLED.clear()
                _RESAMPLED.update(key=key, value=resample(d, imb, seed))
            Xfit, ytr, resample_info = _RESAMPLED["value"]
            fit_imb = "none"
            if seed == 0 and not tag:
                diag = overlap_diagnostics(d, Xfit, ytr)
        proba_fn, info = fit_model(model, params, d_fit, imb=fit_imb, seed=seed, device=device, Xtr=Xfit, ytr=ytr)
        t1 = time.time()
        P = proba_fn(d["Xte"])
        infer_s = time.time() - t1
        yp = P.argmax(1)
        pva = proba_fn(d["Xva"]).argmax(1)
    except Exception as e:
        ensure_dir(out)
        (out / "FAILED.txt").write_text(traceback.format_exc())
        logger.error(f"[run] FAILED {out}: {e}")
        return "failed"
    from .metrics import compute_metrics
    keep_p = model in KEEP_PROBA
    masks = {"unambiguous": ~d["amb_te"], "novel": d["novel_te"]}
    res, tabs, cm = evaluate_subsets(d["yte"], yp, d["classes"], P if keep_p else None, masks)
    res["validation"] = compute_metrics(d["yva"], pva, d["classes"])[0]
    m = info.pop("model_object")
    hist = info.pop("history", None)
    ensure_dir(out)
    if hist:
        save_csv(pd.DataFrame(hist), out / "history.csv")
    _save_model(m, model, out)
    arrays = dict(idx_te=d["idx_te"].astype(np.int32), y_true=d["yte"].astype(np.int16), y_pred=yp.astype(np.int16))
    if keep_p:
        arrays["proba"] = P.astype(np.float16)
    save_npz(out / "preds.npz", **arrays)
    save_csv(pd.DataFrame(cm, index=d["classes"], columns=d["classes"]), out / "confusion.csv", index=True)
    long = pd.concat([t.assign(subset=k) for k, t in tabs.items()], ignore_index=True)
    save_csv(long, out / "per_class.csv")
    cfg = dict(dataset=dataset, task=task, variant=variant, model=model, imbalance=imb, seed=seed, tag=tag,
               shuffle_labels=shuffle_labels, params=params, device=device, n_features=int(d["Xtr"].shape[1]),
               feature_names=d["pp"].feature_names, n_train=int(len(d["ytr"])), n_val=int(len(d["yva"])),
               n_test=int(len(d["yte"])), n_test_unambiguous=int((~d["amb_te"]).sum()),
               n_test_novel=int(d["novel_te"].sum()), classes=d["classes"],
               train_seconds=info.get("train_seconds"), test_inference_seconds=infer_s,
               wall_seconds=time.time() - t0, info=info, host=platform.node(), env=_ENV)
    if resample_info is not None:
        cfg["resampling"] = resample_info
    if diag is not None:
        save_json(diag, out / "synthetic_overlap.json")
    save_json(cfg, out / "config.json")
    save_json(res, out / "metrics.json")
    (out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    try:
        os.sync()                                  # push the run's files towards Drive before the next run
    except (AttributeError, OSError):
        pass
    if (out / "FAILED.txt").exists():
        (out / "FAILED.txt").unlink()
    logger.info(f"[run] {dataset}/{task}/{variant}/{model}/{imb}{'/' + tag if tag else ''}/s{seed}: "
                f"test macro-F1 {res['full']['macro_f1']:.4f} | unamb {res['unambiguous'].get('macro_f1', float('nan')):.4f}"
                f" | novel {res['novel'].get('macro_f1', float('nan')):.4f} | {time.time() - t0:.0f}s on {device}")
    return "done"


def _save_model(m, model, out):
    try:
        if model in ("mlp_s", "mlp_s_wide", "mlp_d") or model.startswith("f8_"):
            import torch
            torch.save(m.state_dict(), out / "model.pt")
        elif model == "lgbm":                       # gzip: CICIoT2023 models are hundreds of MB as text
            import gzip
            with gzip.open(out / ".model_lgbm.txt.gz.tmp", "wt", compresslevel=6) as f:
                f.write(m.booster_.model_to_string())
            os.replace(out / ".model_lgbm.txt.gz.tmp", out / "model_lgbm.txt.gz")
        elif model == "xgb":
            m.save_model(str(out / "model_xgb.json"))
        elif model in ("lr", "dt"):
            import pickle
            with open(out / "model.pkl", "wb") as f:
                pickle.dump(m, f, protocol=4)
    except Exception:
        (out / "MODEL_SAVE_FAILED.txt").write_text(traceback.format_exc())


def collect_results():
    """Aggregate every completed run into results/summary_runs.csv (one row per run x subset)."""
    rows = []
    for mj in (C.PROJECT_ROOT / "results").rglob("metrics.json"):
        cfg = load_json(mj.parent / "config.json")
        res = load_json(mj)
        for subset, m in res.items():
            rows.append({**{k: cfg[k] for k in ("dataset", "task", "variant", "model", "imbalance", "seed", "tag",
                                                 "n_features", "train_seconds", "device")},
                         "subset": subset, **{k: v for k, v in m.items() if not isinstance(v, (dict, list))}})
    df = pd.DataFrame(rows)
    if len(df):
        save_csv(df, C.PROJECT_ROOT / "results" / "summary_runs.csv")
    return df

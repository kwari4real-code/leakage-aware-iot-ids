"""Hyperparameter optimisation (Optuna, TPE sampler, fixed seed).

Protocol (pre-registered):
- tuned once per (dataset, task, model) on split 0: training subsample (<= HPO_MAX_TRAIN rows, small classes
  kept whole) and the full split-0 validation set; objective = validation macro-F1;
- tuned WITHOUT imbalance handling; the selected hyperparameters are then frozen and reused for every
  imbalance strategy, feature variant and split, so later comparisons vary one factor at a time;
- equal budget within a family: trees/boosting 25 trials, MLPs 15 trials, logistic regression 10 (1 parameter);
- the test set is never used. Studies are stored in SQLite and resume after interruption.
"""
import json
import shutil

import numpy as np

from . import config as C
from .metrics import compute_metrics
from .models import fit_model
from .utils import ensure_dir, load_json, save_json

HPO_MAX_TRAIN = 200_000
N_TRIALS = {"lr": 10, "dt": 25, "rf": 25, "xgb": 25, "lgbm": 25, "mlp_s": 15, "mlp_s_wide": 15, "mlp_d": 15}


def space(model, trial):
    s = trial.suggest_float, trial.suggest_int, trial.suggest_categorical
    f, i, c = s
    if model == "lr":
        return {"C": f("C", 1e-3, 1e2, log=True), "max_iter": 300}
    if model == "dt":
        return {"max_depth": i("max_depth", 4, 40), "min_samples_leaf": i("min_samples_leaf", 1, 100, log=True),
                "criterion": c("criterion", ["gini", "entropy"])}
    if model == "rf":
        return {"n_estimators": i("n_estimators", 100, 400, step=50), "max_depth": i("max_depth", 10, 40),
                "min_samples_leaf": i("min_samples_leaf", 1, 20, log=True),
                "max_features": c("max_features", ["sqrt", 0.3, 0.5])}
    if model == "xgb":
        return {"learning_rate": f("learning_rate", 0.02, 0.3, log=True), "max_depth": i("max_depth", 3, 12),
                "subsample": f("subsample", 0.6, 1.0), "colsample_bytree": f("colsample_bytree", 0.5, 1.0),
                "min_child_weight": f("min_child_weight", 1, 20, log=True),
                "reg_lambda": f("reg_lambda", 1e-3, 10, log=True)}
    if model == "lgbm":
        return {"learning_rate": f("learning_rate", 0.02, 0.3, log=True),
                "num_leaves": i("num_leaves", 15, 255, log=True),
                "min_child_samples": i("min_child_samples", 5, 200, log=True),
                "colsample_bytree": f("colsample_bytree", 0.5, 1.0), "subsample": f("subsample", 0.6, 1.0),
                "reg_lambda": f("reg_lambda", 1e-3, 10, log=True)}
    if model in ("mlp_s", "mlp_s_wide", "mlp_d"):
        return {"lr": f("lr", 1e-4, 3e-3, log=True), "weight_decay": f("weight_decay", 1e-6, 1e-3, log=True),
                "dropout": f("dropout", 0.0, 0.5)}
    raise ValueError(model)


def hpo_subsample(y, max_rows, seed):
    """Water-filling: every class keeps min(n_k, q) rows with q chosen so the total is <= max_rows."""
    counts = np.bincount(y)
    if counts.sum() <= max_rows:
        return np.arange(len(y))
    lo, hi = 0, counts.max()
    while lo < hi:
        q = (lo + hi + 1) // 2
        if np.minimum(counts, q).sum() <= max_rows:
            lo = q
        else:
            hi = q - 1
    rng = np.random.default_rng(seed)
    idx = [rng.permutation(np.flatnonzero(y == k))[:lo] for k in range(len(counts))]
    return np.sort(np.concatenate(idx))


def hpo_dir(dataset, task):
    return ensure_dir(C.PROJECT_ROOT / "hpo" / dataset / task)


def best_params(dataset, task, model):
    p = load_json(hpo_dir(dataset, task) / f"{model}_best.json")
    return None if p is None else p["params"]


def tune(d, model, device, logger=None, n_trials=None):
    """d = prepare_split(dataset, seed=0, variant='main', task=...)."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    dataset, task = d["dataset"], d["task"]
    out = hpo_dir(dataset, task)
    if (out / f"{model}_best.json").exists():
        return best_params(dataset, task, model)
    n_trials = n_trials or N_TRIALS[model]
    sub = hpo_subsample(d["ytr"], HPO_MAX_TRAIN, seed=0)
    Xs, ys = d["Xtr"][sub], d["ytr"][sub]
    # SQLite is unreliable on network/FUSE file systems (Google Drive): keep the live database on local disk
    # and copy it to the project folder after every trial; restore it from there after a disconnect.
    db_proj = out / (model + ".db")
    db_live = db_proj
    if C.LOCAL_SCRATCH is not None:
        db_live = ensure_dir(C.LOCAL_SCRATCH / "hpo" / dataset / task) / (model + ".db")
        if db_proj.exists() and (not db_live.exists() or db_proj.stat().st_size > db_live.stat().st_size):
            shutil.copyfile(db_proj, db_live)
    storage = f"sqlite:///{db_live.resolve().as_posix()}"   # forward slashes also on Windows
    study = optuna.create_study(study_name=model, storage=storage, load_if_exists=True, direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=0),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3))
    done = [t for t in study.trials if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)]

    def objective(trial):
        params = space(model, trial)
        proba, info = fit_model(model, params, d, imb="none", seed=0, device=device, trial=trial, Xtr=Xs, ytr=ys)
        f1 = compute_metrics(d["yva"], proba(d["Xva"]).argmax(1), d["classes"])[0]["macro_f1"]
        trial.set_user_attr("train_seconds", info["train_seconds"])
        if "best_iteration" in info:
            trial.set_user_attr("best_iteration", info["best_iteration"])
        if logger:
            logger.info(f"[hpo] {dataset}/{task}/{model} trial {trial.number}: val macro-F1 {f1:.4f} "
                        f"({info['train_seconds']:.0f}s)")
        return f1

    remaining = n_trials - len(done)
    if remaining > 0:
        def sync(study_, trial_):
            if db_live != db_proj:
                tmp = db_proj.with_suffix(".db.tmp")
                shutil.copyfile(db_live, tmp)
                tmp.replace(db_proj)
        study.optimize(objective, n_trials=remaining, catch=(MemoryError,), callbacks=[sync])
    best = study.best_trial
    params = dict(best.params)
    fixed = {"lr": {"max_iter": 300}}.get(model, {})
    params.update(fixed)
    save_json({"params": params, "val_macro_f1": best.value, "trial": best.number, "n_trials": n_trials,
               "hpo_train_rows": int(len(sub)), "user_attrs": best.user_attrs,
               "all_trials": [{"number": t.number, "state": t.state.name, "value": t.value, "params": t.params}
                              for t in study.trials]},
              out / f"{model}_best.json")
    return params

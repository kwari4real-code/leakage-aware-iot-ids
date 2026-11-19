"""Stage 8: controlled factorial ablation of the MLP and training-fold feature selection (approved 2026-11-12).

Factorial (2 x 2 x 2 x 2 = 16 configurations per dataset, task 'label', feature set 'main')
  depth      2 vs 4 hidden layers at a matched parameter count: depth 4 = MLP-D widths (512-256-128-64);
             depth 2 = two equal layers sized to the parameter count of MLP-D (the MLP-S-wide shape)
  bn         batch normalisation off / on (Linear -> BN -> ReLU -> Dropout)
  dropout    0 vs DROPOUT_ON (fixed 0.3 on every dataset: the Stage 6 tuned MLP-D rates were 0.01-0.14, too
             close to 0 to define an informative 'on' level)
  imbalance  none vs SMOTE (Stage 7 SMOTE: classes below 20 % of the largest raised to that floor, k = 5)
Fixed: Stage 6 MLP-D weight decay, AdamW, batch 1024, max 50 epochs, patience 5 on validation macro-F1.
Learning rate: chosen per configuration on split 0 from LR_MULTS x the tuned MLP-D rate, by VALIDATION macro-F1
only (the test metrics of the candidates are never used). The chosen candidate is the split-0 result; splits 1-4
are trained with the chosen rate. Weight initialisation is seeded per split.

Feature-selection add-on: MLP-D (Stage 6 hyperparameters, no imbalance handling) on the top 25 / 50 / 75 % of the
'main' input variables ranked by mutual information on the training rows of the same split; splits 0-2.

Run folders: results/<ds>/label/main/f8_d<2|4>_bn<0|1>_do<0|1>__<none|smote>__f8/s<seed>   (final runs)
             .../__f8lr<mult>/s0   (learning-rate candidates)
             results/<ds>/label/fs<25|50|75>/mlp_d__none__fs/s<seed>
"""
import itertools
import json
import shutil
import time
import traceback

import numpy as np
import pandas as pd

from . import config as C
from .hpo import best_params
from .models import get_device
from .runner import collect_results, execute, run_dir
from .utils import ensure_dir, get_logger, load_json, save_csv, save_json

DEPTHS, BNS, DOS, IMBS = (2, 4), (0, 1), (0, 1), ("none", "smote")
DROPOUT_ON = 0.3
LR_MULTS = (1 / 3, 1.0, 3.0)
FINAL_TAG = "f8"
FS_PERCENTS = (25, 50, 75)
FS_SEEDS = (0, 1, 2)
FACTORS = ("depth", "bn", "dropout", "smote")


def configs():
    return [(f"f8_d{d}_bn{b}_do{o}", imb) for d, b, o, imb in itertools.product(DEPTHS, BNS, DOS, IMBS)]


def lr_tag(mult):
    return f"f8lr{mult:.3g}"


def _params(ds, model, mult):
    base = best_params(ds, "label", "mlp_d")
    if base is None:
        return None
    do = int(model.split("_do")[1])
    return {"lr": base["lr"] * mult, "weight_decay": base["weight_decay"], "dropout": DROPOUT_ON if do else 0.0,
            "lr_multiplier": mult}


def _sel_path(ds):
    return C.PROJECT_ROOT / "results_stage8" / ds / "lr_selection.json"


def _select_lr(ds, model, imb, log):
    """Choose the LR multiplier with the best split-0 validation macro-F1; copy that run to the final tag."""
    sel = load_json(_sel_path(ds)) or {}
    key = f"{model}__{imb}"
    final = run_dir(ds, "label", "main", model, imb, 0, FINAL_TAG)
    if key in sel and (final / "DONE").exists():
        return sel[key]["lr_multiplier"]
    vals = {}
    for m in LR_MULTS:
        met = load_json(run_dir(ds, "label", "main", model, imb, 0, lr_tag(m)) / "metrics.json")
        if met is None:
            return None
        vals[m] = met["validation"]["macro_f1"]
    best = max(LR_MULTS, key=lambda m: (round(vals[m], 12), m == 1.0))
    src = run_dir(ds, "label", "main", model, imb, 0, lr_tag(best))
    if final.exists():
        shutil.rmtree(final)
    shutil.copytree(src, final)
    cfg = load_json(final / "config.json")
    cfg["tag"] = FINAL_TAG
    cfg["lr_selection"] = {"candidates_val_macro_f1": {f"{m:.3g}": v for m, v in vals.items()}, "chosen": best}
    save_json(cfg, final / "config.json")
    sel[key] = {"lr_multiplier": best, "val_macro_f1": {f"{m:.3g}": v for m, v in vals.items()}}
    save_json(sel, ensure_dir(_sel_path(ds).parent) / "lr_selection.json")
    log.info(f"[stage8] {ds} {key}: LR x{best:.3g} chosen (validation macro-F1 "
             + ", ".join(f"x{m:.3g}={v:.4f}" for m, v in vals.items()) + ")")
    return best


def stage8_plan(datasets=None):
    """Learning-rate candidates on split 0 for every dataset first, then splits 1-4 dataset by dataset."""
    ds_list = list(datasets or C.RUN_ORDER)
    jobs = [("cand", ds, m, imb, 0, mult) for ds in ds_list for m, imb in configs() for mult in LR_MULTS]
    jobs += [("final", ds, m, imb, s, None) for ds in ds_list for s in C.SPLIT_SEEDS if s != 0
             for m, imb in configs()]
    return jobs


def run_stage8(datasets=None, max_hours=None, device=None):
    device = device or get_device()
    log = get_logger("stage8", C.PROJECT_ROOT / "logs" / "stage8.log")
    jobs = stage8_plan(datasets)
    log.info(f"===== Stage 8 start: {len(jobs)} planned runs, device {device} =====")
    t_end = None if max_hours is None else time.time() + max_hours * 3600
    counts = {}
    selected = set()
    for kind, ds, model, imb, seed, mult in jobs:
        if t_end and time.time() > t_end:
            log.info("[stage8] time budget reached - re-run to continue")
            break
        if kind == "final" and (ds, model, imb) not in selected:
            if _select_lr(ds, model, imb, log) is None:
                log.warning(f"[stage8] {ds} {model}__{imb}: LR candidates incomplete; skipping its splits")
                selected.add((ds, model, imb))      # warn once
                continue
            selected.add((ds, model, imb))
        if kind == "final":
            sel = load_json(_sel_path(ds)) or {}
            if f"{model}__{imb}" not in sel:
                continue
            mult = sel[f"{model}__{imb}"]["lr_multiplier"]
        params = _params(ds, model, mult)
        if params is None:
            log.warning(f"[stage8] {ds}: no Stage 6 MLP-D hyperparameters")
            continue
        tag = lr_tag(mult) if kind == "cand" else FINAL_TAG
        try:
            st = execute(ds, "label", "main", model, imb, seed, params, device, log, tag=tag)
        except Exception:
            log.error(f"[stage8] {ds}/{model}/{imb}/s{seed} crashed:\n{traceback.format_exc()}")
            st = "failed"
        counts[st] = counts.get(st, 0) + 1
    for ds in datasets or C.RUN_ORDER:                    # make sure every finished candidate set is selected
        for model, imb in configs():
            _select_lr(ds, model, imb, log)
    collect_results()
    log.info(f"===== Stage 8 stop: {counts} =====")
    return counts


def run_feature_selection(datasets=None, device=None):
    device = device or get_device()
    log = get_logger("stage8", C.PROJECT_ROOT / "logs" / "stage8.log")
    counts = {}
    for ds in datasets or C.RUN_ORDER:
        params = best_params(ds, "label", "mlp_d")
        for seed in FS_SEEDS:
            for k in FS_PERCENTS:
                try:
                    st = execute(ds, "label", f"fs{k}", "mlp_d", "none", seed, params, device, log, tag="fs")
                except Exception:
                    log.error(f"[stage8-fs] {ds}/fs{k}/s{seed} crashed:\n{traceback.format_exc()}")
                    st = "failed"
                counts[st] = counts.get(st, 0) + 1
    collect_results()
    log.info(f"===== Stage 8 feature selection: {counts} =====")
    return counts


def stage8_status():
    rows = []
    for kind, ds, model, imb, seed, mult in stage8_plan():
        tag = lr_tag(mult) if kind == "cand" else FINAL_TAG
        p = run_dir(ds, "label", "main", model, imb, seed, tag)
        rows.append({"dataset": ds, "part": "LR candidates (split 0)" if kind == "cand" else "splits 1-4",
                     "done": (p / "DONE").exists(), "failed": (p / "FAILED.txt").exists()})
    for ds in C.RUN_ORDER:
        for seed in FS_SEEDS:
            for k in FS_PERCENTS:
                p = run_dir(ds, "label", f"fs{k}", "mlp_d", "none", seed, "fs")
                rows.append({"dataset": ds, "part": "feature selection", "done": (p / "DONE").exists(),
                             "failed": (p / "FAILED.txt").exists()})
    df = pd.DataFrame(rows)
    return df.groupby(["dataset", "part"]).agg(planned=("done", "size"), done=("done", "sum"),
                                              failed=("failed", "sum")).reset_index()


# ------------------------------------------------------------------ analysis
def _rare_classes(ds, n=3):
    p = run_dir(ds, "label", "main", "mlp_d", "none", 0) / "per_class.csv"
    if not p.exists():
        return None
    pc = pd.read_csv(p)
    return list(pc[pc.subset == "full"].sort_values("support")["class"].head(n))


def factorial_runs():
    """One row per final factorial run: factor levels, metrics and rare-class F1."""
    rows = []
    for ds in C.RUN_ORDER:
        rare = _rare_classes(ds)
        for model, imb in configs():
            for seed in C.SPLIT_SEEDS:
                d = run_dir(ds, "label", "main", model, imb, seed, FINAL_TAG)
                met, cfg = load_json(d / "metrics.json"), load_json(d / "config.json")
                if met is None or cfg is None:
                    continue
                pc = pd.read_csv(d / "per_class.csv")
                pc = pc[pc.subset == "full"].set_index("class")
                depth, bn, do = (int(x) for x in (model.split("_d")[1].split("_")[0], model.split("_bn")[1][0],
                                                   model.split("_do")[1][0]))
                rows.append({"dataset": ds, "config": f"{model}__{imb}", "depth": depth, "bn": bn, "dropout": do,
                             "smote": int(imb == "smote"), "seed": seed,
                             "macro_f1": met["full"]["macro_f1"], "weighted_f1": met["full"]["weighted_f1"],
                             "balanced_accuracy": met["full"]["balanced_accuracy"],
                             "benign_FPR": met["full"].get("binary_FPR"),
                             "rare3_f1": float(pc.loc[rare, "f1"].mean()) if rare else np.nan,
                             "n_params": cfg["info"].get("n_params"),
                             "lr_multiplier": cfg["params"].get("lr_multiplier"),
                             "epochs": cfg["info"].get("epochs_run")})
    return pd.DataFrame(rows)


def factorial_effects(df, response="macro_f1"):
    """Per dataset: OLS with split as a block, main effects and all two-way interactions of the four +-1 coded
    factors. An effect is the change in the response from the low to the high level, averaged over the other
    factors (= 2 x coefficient). 95 % CI and p from the t distribution on the residual degrees of freedom;
    Holm correction over the 10 effects of each dataset and response."""
    from scipy import stats
    out = []
    for ds, g in df.groupby("dataset"):
        full = g.groupby("seed")["config"].nunique()
        seeds = full[full == 16].index
        g = g[g.seed.isin(seeds)].dropna(subset=[response])
        if len(seeds) < 2:
            continue
        z = {"depth": (g.depth == 4) * 2 - 1, "bn": g.bn * 2 - 1, "dropout": g.dropout * 2 - 1,
             "smote": g.smote * 2 - 1}
        cols, names = [], []
        for s in seeds:
            cols.append((g.seed == s).astype(float).to_numpy())
            names.append(f"split{s}")
        terms = list(FACTORS) + [f"{a} x {b}" for a, b in itertools.combinations(FACTORS, 2)]
        for t in terms:
            parts = t.split(" x ")
            cols.append(np.prod([z[p].to_numpy(float) for p in parts], axis=0))
            names.append(t)
        X = np.column_stack(cols)
        y = g[response].to_numpy(float)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        dfree = len(y) - X.shape[1]
        s2 = resid @ resid / dfree
        cov = s2 * np.linalg.inv(X.T @ X)
        tq = stats.t.ppf(0.975, dfree)
        rows = []
        for i, nm in enumerate(names):
            if nm.startswith("split"):
                continue
            est, se = 2 * beta[i], 2 * np.sqrt(cov[i, i])
            tval = est / se if se > 0 else np.nan
            rows.append({"dataset": ds, "response": response, "effect": nm, "estimate": est,
                         "ci_low": est - tq * se, "ci_high": est + tq * se, "t": tval,
                         "p": 2 * stats.t.sf(abs(tval), dfree) if se > 0 else np.nan,
                         "df_resid": dfree, "splits": len(seeds)})
        r = pd.DataFrame(rows)
        r["p_holm"] = holm(r["p"].to_numpy())
        out.append(r)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def holm(p):
    p = np.asarray(p, float)
    adj = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.argsort(p[ok])
    m = ok.sum()
    vals = np.minimum(1, (m - np.arange(m)) * p[ok][idx])
    vals = np.maximum.accumulate(vals)
    tmp = np.empty(m)
    tmp[idx] = vals
    adj[ok] = tmp
    return adj


def feature_selection_runs():
    rows = []
    for ds in C.RUN_ORDER:
        for seed in FS_SEEDS:
            ref = load_json(run_dir(ds, "label", "main", "mlp_d", "none", seed) / "metrics.json")
            refc = load_json(run_dir(ds, "label", "main", "mlp_d", "none", seed) / "config.json")
            for k in [100] + list(FS_PERCENTS):
                d = run_dir(ds, "label", "main", "mlp_d", "none", seed) if k == 100 else \
                    run_dir(ds, "label", f"fs{k}", "mlp_d", "none", seed, "fs")
                met, cfg = load_json(d / "metrics.json"), load_json(d / "config.json")
                if met is None:
                    continue
                from .preprocess import fs_columns, load_workset, variant_columns
                nvar = len(variant_columns(load_workset(ds)[1], "main")) if k == 100 else len(fs_columns(ds, seed, k))
                rows.append({"dataset": ds, "percent_kept": k, "seed": seed, "n_input_variables": nvar,
                             "n_encoded_features": cfg["n_features"], "macro_f1": met["full"]["macro_f1"],
                             "delta_vs_all": met["full"]["macro_f1"] - ref["full"]["macro_f1"] if ref else np.nan,
                             "ref_n_features": refc["n_features"] if refc else None})
    return pd.DataFrame(rows)


def write_stage8_report():
    out = ensure_dir(C.PROJECT_ROOT / "reports_stage8")
    fr = factorial_runs()
    res = {}
    if len(fr):
        save_csv(fr, out / "T8_factorial_runs.csv")
        eff = pd.concat([factorial_effects(fr, r) for r in ("macro_f1", "rare3_f1", "balanced_accuracy")],
                        ignore_index=True)
        save_csv(eff, out / "T8_factorial_effects.csv")
        res["factorial_runs"], res["effects"] = len(fr), len(eff)
    fs = feature_selection_runs()
    if len(fs):
        save_csv(fs, out / "T8_feature_selection_runs.csv")
        res["feature_selection_runs"] = len(fs)
    sel = {ds: load_json(_sel_path(ds)) for ds in C.RUN_ORDER if _sel_path(ds).exists()}
    if sel:
        save_json(sel, out / "lr_selection_all.json")
    return res

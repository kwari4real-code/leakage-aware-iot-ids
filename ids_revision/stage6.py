"""Stage 6 orchestration (approved 2026-11-02). Long, resumable, overnight-friendly.

Phases (run in this order; every unit of work is skipped once complete):
  A  HPO for LightGBM and MLP-D (split 0, task 'label', variant 'main')
  B  Shortcut-feature ablation (B5): LightGBM + MLP-D, splits 0-2, no imbalance handling
       NetFlow: main | all_ports | no_dst | no_ports | no_ttl      CICIoT2023: main | no_artefact
  C  Label-shuffle sanity check: LightGBM, split 0, shuffled training/validation labels
  D  HPO for LR, DT, RF, XGBoost, MLP-S, MLP-S-wide
  E  Baselines (B2), reduced scope approved 2026-11-05: 8 models x splits 0-4 x 4 datasets, no imbalance
     handling (imbalance strategies are compared in Stage 7 on LightGBM and MLP-D); CICIoT2023 8-category
     task with LightGBM and MLP-D only (reuses the 34-class hyperparameters)
Pre-registered: 'main' is the primary feature set whatever phase B shows.
"""
import time
import traceback
import zipfile

import numpy as np
import pandas as pd

from . import config as C
from .hpo import best_params, tune
from .models import MODELS, get_device
from .preprocess import VARIANTS, load_workset, prepare_split
from .runner import collect_results, execute, get_data
from .utils import df_markdown, ensure_dir, get_logger, load_json

DATASETS = list(C.RUN_ORDER)
ABLATION_MODELS = ["lgbm", "mlp_d"]


def _kind(ds):
    return load_workset(ds)[1]["kind"]


def _tasks(ds):
    return ["label", "cat8"] if _kind(ds) == "ciciot" else ["label"]


def _params(ds, model):
    p = best_params(ds, "label", model)
    if p is None:
        raise RuntimeError(f"No tuned hyperparameters for {ds}/{model}; run its HPO phase first.")
    return p


GPU_MODELS = ["xgb", "mlp_s", "mlp_s_wide", "mlp_d"]     # benefit from a GPU
CPU_MODELS = ["lr", "dt", "rf", "lgbm"]                 # CPU-only implementations


def run_stage6(phases="ABCDE", datasets=None, max_hours=None, device=None, models=None):
    """`models` restricts the work to a subset (e.g. GPU_MODELS in a GPU session, CPU_MODELS in a CPU session).
    Phases whose models are all excluded are skipped; nothing else changes, so sessions can be combined freely."""
    datasets = datasets or DATASETS
    device = device or get_device()
    log = get_logger("stage6", C.PROJECT_ROOT / "logs" / "stage6.log")
    allowed = set(models or MODELS)
    log.info(f"===== Stage 6 start: phases {phases}, device {device}, models {sorted(allowed)} =====")
    t_end = None if max_hours is None else time.time() + max_hours * 3600
    counts = {"done": 0, "skipped": 0, "failed": 0}

    def out_of_time():
        return t_end is not None and time.time() > t_end

    def do_hpo(models):
        for ds in datasets:
            for model in [m for m in models if m in allowed]:
                if out_of_time():
                    return
                if best_params(ds, "label", model) is None:
                    log.info(f"[hpo] {ds}/{model}: tuning")
                    try:
                        tune(get_data(ds, "label", "main", 0), model, device, log)
                    except Exception:
                        log.error(f"[hpo] {ds}/{model} failed:\n{traceback.format_exc()}")

    def do_runs(jobs):
        for (ds, task, variant, seed), models in jobs:
            for model, imb, tag, shuffle in models:
                if model not in allowed:
                    continue
                if out_of_time():
                    log.info("[stage6] time budget reached - stopping cleanly (re-run to continue)")
                    return
                try:
                    st = execute(ds, task, variant, model, imb, seed, _params(ds, model), device, log,
                                 tag=tag, shuffle_labels=shuffle)
                except Exception:
                    log.error(f"[run] {ds}/{task}/{variant}/{model}/{imb}/s{seed} crashed:\n{traceback.format_exc()}")
                    st = "failed"
                counts[st] = counts.get(st, 0) + 1

    if "A" in phases:
        do_hpo(ABLATION_MODELS)
    if "B" in phases:
        jobs = []
        for ds in datasets:
            for variant in VARIANTS[_kind(ds)]:
                for seed in (0, 1, 2):
                    jobs.append(((ds, "label", variant, seed), [(m, "none", "", False) for m in ABLATION_MODELS]))
        do_runs(jobs)
    if "C" in phases:
        do_runs([((ds, "label", "main", 0), [("lgbm", "none", "shuffled", True)]) for ds in datasets])
    if "D" in phases:
        do_hpo([m for m in MODELS if m not in ABLATION_MODELS])
    if "E" in phases:
        jobs = []
        for ds in datasets:
            for task in _tasks(ds):
                models_t = MODELS if task == "label" else ABLATION_MODELS
                for seed in C.SPLIT_SEEDS:
                    jobs.append(((ds, task, "main", seed), [(m, "none", "", False) for m in models_t]))
        do_runs(jobs)
    collect_results()
    log.info(f"===== Stage 6 stop: {counts} =====")
    return counts


def stage6_status():
    """Progress overview: planned vs completed runs and HPO studies."""
    rows = []
    for ds in DATASETS:
        hpo = {m: best_params(ds, "label", m) is not None for m in MODELS}
        res = C.PROJECT_ROOT / "results" / ds
        done = len(list(res.rglob("DONE"))) if res.exists() else 0
        failed = len(list(res.rglob("FAILED.txt"))) if res.exists() else 0
        n_var = len(VARIANTS[_kind(ds)])
        planned = (n_var - 1) * 3 * 2 + 1 + 5 * len(MODELS) + (5 * len(ABLATION_MODELS) if len(_tasks(ds)) > 1 else 0)
        rows.append({"dataset": ds, "hpo_done": f"{sum(hpo.values())}/{len(MODELS)}", "runs_done": done,
                     "runs_planned": planned, "failed": failed})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ summaries for review
def _agg(df, keys, metric):
    g = df.groupby(keys)[metric]
    return g.mean().round(4).astype(str) + " ± " + g.std().round(4).astype(str) + " (n=" + g.size().astype(str) + ")"


def write_stage6_bundle():
    df = collect_results()
    out = ensure_dir(C.PROJECT_ROOT / "reports_stage6")
    lines = ["# Stage 6 report", "", df_markdown(stage6_status()), ""]
    if len(df):
        base = df[(df.tag.fillna("") == "")]
        abl = base[base.model.isin(ABLATION_MODELS) & (base.imbalance == "none") & (base.task == "label")
                   & base.seed.isin([0, 1, 2])]
        if len(abl):
            t = pd.DataFrame({"macro_f1": _agg(abl, ["dataset", "model", "variant", "subset"], "macro_f1")}).reset_index()
            t = t[t.subset.isin(["full", "unambiguous", "novel"])].pivot_table(
                index=["dataset", "model", "variant"], columns="subset", values="macro_f1", aggfunc="first").reset_index()
            t.to_csv(out / "T_shortcut_ablation.csv", index=False)
            lines += ["## Shortcut-feature ablation (macro-F1, mean ± SD over splits)", "", df_markdown(t), ""]
        b2 = base[(base.variant == "main") & (base.subset == "full")]
        if len(b2):
            mets = ["macro_f1", "weighted_f1", "balanced_accuracy", "mcc", "binary_FPR", "binary_FNR"]
            t = pd.concat({m: _agg(b2, ["dataset", "task", "model", "imbalance"], m) for m in mets}, axis=1).reset_index()
            t.to_csv(out / "T_baselines_full_test.csv", index=False)
            lines += ["## Baselines (full test set, mean ± SD over splits)", "", df_markdown(t), ""]
        sh = df[df.tag == "shuffled"]
        if len(sh):
            t = sh[sh.subset == "full"][["dataset", "macro_f1", "accuracy", "balanced_accuracy"]]
            lines += ["## Label-shuffle sanity check (LightGBM, split 0)", "", df_markdown(t, "{:.4f}"), ""]
        hp = []
        for ds in DATASETS:
            for m in MODELS:
                j = load_json(C.PROJECT_ROOT / "hpo" / ds / "label" / f"{m}_best.json")
                if j:
                    hp.append({"dataset": ds, "model": m, "val_macro_f1": round(j["val_macro_f1"], 4),
                               "params": str(j["params"])})
        if hp:
            pd.DataFrame(hp).to_csv(out / "T_hpo_best.csv", index=False)
            lines += ["## HPO (split-0 validation macro-F1)", "", df_markdown(pd.DataFrame(hp)), ""]
    md = "\n".join(lines)
    (out / "STAGE6_REPORT.md").write_text(md, encoding="utf-8")
    z = C.PROJECT_ROOT / "stage6_review_bundle.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in out.glob("*"):
            zf.write(f, f"reports_stage6/{f.name}")
        if (C.PROJECT_ROOT / "results" / "summary_runs.csv").exists():
            zf.write(C.PROJECT_ROOT / "results" / "summary_runs.csv", "summary_runs.csv")
        for f in (C.PROJECT_ROOT / "results").rglob("per_class.csv"):
            zf.write(f, "per_class/" + f.parent.relative_to(C.PROJECT_ROOT / "results").as_posix().replace("/", "__") + ".csv")
        for f in (C.PROJECT_ROOT / "results").rglob("FAILED.txt"):
            zf.write(f, "failed/" + f.parent.relative_to(C.PROJECT_ROOT / "results").as_posix().replace("/", "__") + ".txt")
        for f in (C.PROJECT_ROOT / "hpo").rglob("*_best.json"):
            zf.write(f, "hpo/" + f.relative_to(C.PROJECT_ROOT / "hpo").as_posix().replace("/", "__"))
        if (C.PROJECT_ROOT / "logs" / "stage6.log").exists():
            zf.write(C.PROJECT_ROOT / "logs" / "stage6.log", "stage6.log")
    return z

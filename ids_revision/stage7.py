"""Stage 7 orchestration: imbalance-handling comparison on LightGBM and MLP-D (approved 2026-11-07).

Splits: MLP-D 0-4 on every dataset; LightGBM 0-4 on UNSW-NB15 and BoT-IoT and LGBM_SEEDS_LARGE (default 0-2) on
ToN-IoT and CICIoT2023, where one LightGBM run takes 18-45+ CPU-minutes. Changing LGBM_SEEDS_LARGE to (0,1,2,3,4)
later adds only the missing runs. Task 'label', feature set 'main', Stage 6 hyperparameters.
"""
import time
import traceback

from . import config as C
from .hpo import best_params
from .imbalance import STRATEGIES
from .models import get_device
from .runner import collect_results, execute
from .utils import get_logger

LARGE = ("NF-ToN-IoT-v3", "CICIoT2023")
LGBM_SEEDS_LARGE = (0, 1, 2)


def _seeds(ds, model):
    if model == "lgbm" and ds in LARGE:
        return tuple(LGBM_SEEDS_LARGE)
    return tuple(C.SPLIT_SEEDS)


def stage7_plan(models=("lgbm", "mlp_d"), datasets=None):
    jobs = []
    for ds in datasets or C.RUN_ORDER:
        for seed in C.SPLIT_SEEDS:                       # grouped by split so preprocessing is fitted once
            for m in models:
                if seed in _seeds(ds, m):
                    jobs += [(ds, m, s, seed) for s in STRATEGIES[m]]
    return jobs


def run_stage7(models=("lgbm", "mlp_d"), datasets=None, max_hours=None, device=None):
    device = device or get_device()
    log = get_logger("stage7", C.PROJECT_ROOT / "logs" / "stage7.log")
    jobs = stage7_plan(models, datasets)
    log.info(f"===== Stage 7 start: {len(jobs)} planned runs, models {list(models)}, device {device} =====")
    t_end = None if max_hours is None else time.time() + max_hours * 3600
    counts = {}
    for ds, m, strat, seed in jobs:
        if t_end and time.time() > t_end:
            log.info("[stage7] time budget reached - re-run to continue")
            break
        params = best_params(ds, "label", m)
        if params is None:
            log.warning(f"[stage7] {ds}/{m}: no Stage 6 hyperparameters")
            continue
        try:
            st = execute(ds, "label", "main", m, strat, seed, params, device, log)
        except Exception:
            log.error(f"[stage7] {ds}/{m}/{strat}/s{seed} crashed:\n{traceback.format_exc()}")
            st = "failed"
        counts[st] = counts.get(st, 0) + 1
    collect_results()
    log.info(f"===== Stage 7 stop: {counts} =====")
    return counts


def stage7_status():
    import pandas as pd
    rows = []
    for ds, m, strat, seed in stage7_plan():
        p = C.PROJECT_ROOT / "results" / ds / "label" / "main" / f"{m}__{strat}" / f"s{seed}"
        rows.append({"dataset": ds, "model": m, "strategy": strat, "done": (p / "DONE").exists(),
                     "failed": (p / "FAILED.txt").exists()})
    df = pd.DataFrame(rows)
    return df.groupby(["dataset", "model"]).agg(planned=("done", "size"), done=("done", "sum"),
                                                failed=("failed", "sum")).reset_index()

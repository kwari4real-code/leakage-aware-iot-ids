"""Entry points used by the master notebook: one call per stage, each safe to re-run."""
import pandas as pd

from . import config as C
from .utils import Stages, load_json


def overall_status():
    """One row per dataset: which stages are complete and how many Stage 6 runs exist."""
    rows = []
    for name in C.RUN_ORDER:
        root = C.PROJECT_ROOT / "datasets" / name
        st = Stages(root)
        res = C.PROJECT_ROOT / "results" / name
        hpo = C.PROJECT_ROOT / "hpo" / name / "label"
        rows.append({
            "dataset": name,
            "stage4_data_audit": "complete" if st.done("splits") else ("started" if st.done("schema") else "-"),
            "stage5_preprocessing": "complete" if st.done("stage5_mi") else "-",
            "stage6_hpo_models": len(list(hpo.glob("*_best.json"))) if hpo.exists() else 0,
            "stage6_runs_done": len(list(res.rglob("DONE"))) if res.exists() else 0,
            "stage6_runs_failed": len(list(res.rglob("FAILED.txt"))) if res.exists() else 0,
        })
    return pd.DataFrame(rows)


def run_stage4_all(dataset_paths=None):
    """Stage 4 for every dataset. Completed datasets return immediately; paths are only needed for new ones."""
    from .pipeline import run_stage4
    out = {}
    for name in C.RUN_ORDER:
        path = (dataset_paths or {}).get(name)
        out[name] = run_stage4(name, path)
    return out


def run_stage5_all():
    from .stage5 import run_stage5
    return {name: run_stage5(name) for name in C.RUN_ORDER}

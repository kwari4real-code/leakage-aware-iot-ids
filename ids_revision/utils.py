"""Persistence, logging and resume helpers.

Every output is written atomically (temporary file, then rename), so a disconnect can
never leave a half-written file that a later run mistakes for a finished one.
A stage is complete only when its `.done` marker exists.
"""
import json
import logging
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)
    return Path(p)


def _tmp(path):
    path = Path(path)
    return path.with_name(f".{path.name}.tmp{os.getpid()}")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def save_json(obj, path):
    path = Path(path)
    ensure_dir(path.parent)
    tmp = _tmp(path)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    os.replace(tmp, path)


def load_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_parquet(df, path):
    path = Path(path)
    ensure_dir(path.parent)
    tmp = _tmp(path)
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def save_csv(df, path, index=False):
    path = Path(path)
    ensure_dir(path.parent)
    tmp = _tmp(path)
    df.to_csv(tmp, index=index)
    os.replace(tmp, path)


def save_npz(path, **arrays):
    path = Path(path)
    ensure_dir(path.parent)
    tmp = path.with_name(f".{path.stem}.tmp{os.getpid()}.npz")      # unique per process; np.savez keeps .npz
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def save_fig(fig, path_no_ext, dpi=300):
    path_no_ext = Path(path_no_ext)
    ensure_dir(path_no_ext.parent)
    for ext in ("png", "pdf"):
        final = path_no_ext.with_suffix(f".{ext}")
        tmp = _tmp(final).with_suffix(f".{ext}")
        fig.savefig(tmp, dpi=dpi, bbox_inches="tight")
        os.replace(tmp, final)


class Stages:
    """Completion markers for one dataset: <root>/state/<stage>.done (JSON with summary)."""

    def __init__(self, root):
        self.dir = ensure_dir(Path(root) / "state")

    def done(self, stage):
        return (self.dir / f"{stage}.done").exists()

    def mark(self, stage, info=None):
        save_json({"completed_utc": now(), **(info or {})}, self.dir / f"{stage}.done")

    def info(self, stage):
        return load_json(self.dir / f"{stage}.done", {})

    def reset(self, stage):
        p = self.dir / f"{stage}.done"
        if p.exists():
            p.unlink()


def get_logger(name, log_file):
    ensure_dir(Path(log_file).parent)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for h in list(logger.handlers):
        logger.removeHandler(h)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def env_manifest():
    import importlib
    info = {"timestamp_utc": now(), "python": sys.version.split()[0], "platform": platform.platform(),
            "processor": platform.processor(), "cpu_count": os.cpu_count()}
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:
        pass
    pkgs = {}
    for m in ["numpy", "pandas", "pyarrow", "sklearn", "scipy", "matplotlib", "torch",
              "xgboost", "lightgbm", "imblearn", "statsmodels", "optuna", "shap"]:
        try:
            pkgs[m] = importlib.import_module(m).__version__
        except Exception:
            pkgs[m] = None
    info["packages"] = pkgs
    try:
        import torch
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    except Exception:
        pass
    return info


class Timer:
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        self.seconds = time.time() - self.t0


def df_markdown(df, floatfmt="{:,.4f}"):
    """Small markdown table without the optional `tabulate` dependency."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for v in r.values:
            if isinstance(v, (float, np.floating)):
                cells.append("" if pd.isna(v) else floatfmt.format(v))
            elif isinstance(v, (int, np.integer)):
                cells.append(f"{v:,}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def labels_from_confusion(path):
    """Expand a saved confusion matrix (rows = true, columns = predicted) into (y_true, y_pred) arrays.
    Flow order is lost, so only order-free metrics can be computed from it."""
    import pandas as pd
    cm = pd.read_csv(path, index_col=0).to_numpy().astype(int)
    K = len(cm)
    y = np.repeat(np.repeat(np.arange(K), K), cm.ravel())
    yp = np.repeat(np.tile(np.arange(K), K), cm.ravel())
    return y, yp

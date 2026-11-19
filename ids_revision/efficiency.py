"""Stage 9C: computational efficiency on fixed, recorded hardware.

For every dataset and model (split 0, feature set 'main', no imbalance handling):
  - size: trainable parameters (MLPs, LR), total tree nodes (DT, RF, XGBoost, LightGBM), serialised size on disk;
  - inference: single-flow latency (median and 95th percentile over N_LATENCY calls on random test flows, after
    warm-up) and batch throughput (flows/s on up to N_BATCH test flows), each with 1 thread (a stand-in for a
    constrained device, NOT an edge measurement) and with all available threads; on a GPU runtime the MLPs and
    XGBoost are also measured on the GPU;
  - peak additional memory (RSS sampled every 5 ms) during batch prediction;
  - preprocessing cost per flow (fitted preprocessor applied to raw flows, 1 thread);
  - training time: every model retrained once on TIMING_DATASET split 0 on this runtime (the Stage 6-7 logs mix
    CPU and GPU runtimes and are not comparable).
Saved models are reloaded and their predictions checked against the saved test predictions before timing.
Random Forest models are not stored (size), so RF is retrained here on every dataset.

Output: reports_stage9/efficiency_<cpu|cuda>.csv, training_time_<cpu|cuda>.csv, hardware_<cpu|cuda>.json
"""
import os
import pickle
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .hpo import best_params
from .models import MODELS, fit_model, get_device
from .runner import get_data, run_dir
from .utils import ensure_dir, env_manifest, get_logger, load_json, save_csv, save_json

N_LATENCY = 1000
N_WARMUP = 50
N_BATCH = 100_000
TIMING_DATASET = "NF-BoT-IoT-v3"


class _PeakRSS:
    def __init__(self):
        import psutil
        self.p = psutil.Process()
        self.base = self.p.memory_info().rss
        self.peak = self.base
        self._stop = False

    def __enter__(self):
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()
        return self

    def _run(self):
        while not self._stop:
            self.peak = max(self.peak, self.p.memory_info().rss)
            time.sleep(0.005)

    def __exit__(self, *a):
        self._stop = True
        self.t.join()
        self.peak = max(self.peak, self.p.memory_info().rss)

    @property
    def extra_mb(self):
        return (self.peak - self.base) / 2 ** 20


def hardware():
    info = env_manifest()
    try:
        with open("/proc/cpuinfo") as f:
            names = [line.split(":", 1)[1].strip() for line in f if line.startswith("model name")]
        info["cpu_model"] = names[0] if names else None
        info["logical_cpus"] = len(names) or os.cpu_count()
    except OSError:
        info["cpu_model"] = None
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 2 ** 30, 1)
    except Exception:
        pass
    try:
        import torch
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        info["gpu"] = None
    return info


# ------------------------------------------------------------------ model loading with thread control
class Predictor:
    def __init__(self, model, obj, cfg):
        self.model, self.obj, self.cfg = model, obj, cfg
        self.device = "cpu"

    def set_threads(self, n):
        import torch
        self.threads = n
        torch.set_num_threads(n)
        if self.model in ("rf",):
            self.obj.n_jobs = n
        if self.model == "xgb":
            self.obj.set_params(n_jobs=n)

    def to(self, device):
        self.device = device
        if self.model.startswith("mlp"):
            self.obj.to(device)
        if self.model == "xgb":
            self.obj.set_params(device=device)
        return self

    def predict_proba(self, X):
        if self.model == "lgbm":
            return self.obj.predict(X, num_threads=self.threads)
        if self.model.startswith("mlp"):
            import torch
            from .models import predict_mlp
            out = predict_mlp(self.obj, X, self.device)
            if self.device == "cuda":
                torch.cuda.synchronize()
            return out
        return self.obj.predict_proba(X)

    def n_params(self):
        m = self.model
        if m.startswith("mlp"):
            return int(sum(p.numel() for p in self.obj.parameters())), "parameters"
        if m == "lr":
            return int(self.obj.coef_.size + self.obj.intercept_.size), "parameters"
        if m == "dt":
            return int(self.obj.tree_.node_count), "tree nodes"
        if m == "rf":
            return int(sum(e.tree_.node_count for e in self.obj.estimators_)), "tree nodes"
        if m == "lgbm":
            return int(sum(2 * t["num_leaves"] - 1 for t in self.obj.dump_model()["tree_info"])), "tree nodes"
        if m == "xgb":
            return int(len(self.obj.get_booster().trees_to_dataframe())), "tree nodes"
        return None, None

    def size_bytes(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "m"
            if self.model.startswith("mlp"):
                import torch
                torch.save(self.obj.state_dict(), p)
            elif self.model == "lgbm":
                self.obj.save_model(str(p))
            elif self.model == "xgb":
                p = p.with_suffix(".json")
                self.obj.save_model(str(p))
            else:
                with open(p, "wb") as f:
                    pickle.dump(self.obj, f, protocol=4)
            return p.stat().st_size


def load_predictor(ds, model, d, device_for_rf_training="cpu"):
    rd = run_dir(ds, "label", "main", model, "none", 0)
    cfg = load_json(rd / "config.json")
    K = len(d["classes"])
    if model == "lgbm":
        from .repair import load_lgbm
        obj = load_lgbm(rd)
    elif model == "xgb":
        import xgboost as xgb
        obj = xgb.XGBClassifier()
        obj.load_model(str(rd / "model_xgb.json"))
    elif model in ("lr", "dt"):
        with open(rd / "model.pkl", "rb") as f:
            obj = pickle.load(f)
    elif model.startswith("mlp"):
        import torch
        from .models import _build_mlp
        obj, _ = _build_mlp(model, d["Xtr"].shape[1], K, cfg["params"].get("dropout", 0.0))
        obj.load_state_dict(torch.load(rd / "model.pt", map_location="cpu"))
        obj.eval()
    elif model == "rf":
        _, info = fit_model("rf", best_params(ds, "label", "rf"), d, seed=0, device="cpu")
        obj = info["model_object"]
        cfg = dict(cfg or {}, retrained_here_seconds=info["train_seconds"])
    else:
        raise ValueError(model)
    return Predictor(model, obj, cfg)


def _check(pred, d, rd):
    z = np.load(rd / "preds.npz")
    n = min(20_000, len(d["yte"]))
    yp = pred.predict_proba(d["Xte"][:n]).argmax(1)
    return float(np.mean(yp == z["y_pred"][:n]))


def _latency(pred, X, rng):
    idx = rng.integers(0, len(X), N_LATENCY + N_WARMUP)
    ts = []
    for i, j in enumerate(idx):
        x = X[j:j + 1]
        t = time.perf_counter()
        pred.predict_proba(x)
        if i >= N_WARMUP:
            ts.append(time.perf_counter() - t)
    ts = np.array(ts) * 1e3
    return float(np.median(ts)), float(np.percentile(ts, 95))


def _throughput(pred, X):
    Xb = X[:N_BATCH]
    pred.predict_proba(Xb[:1000])
    with _PeakRSS() as mem:
        t = time.perf_counter()
        pred.predict_proba(Xb)
        dt = time.perf_counter() - t
    return len(Xb) / dt, mem.extra_mb


def _append(path, rows):
    """Append rows to a CSV on Drive at once (results survive a crash)."""
    df = pd.DataFrame(rows)
    old = pd.read_csv(path) if path.exists() else None
    save_csv(df if old is None else pd.concat([old, df], ignore_index=True), path)


def run_efficiency(datasets=None, models=None):
    """Resumable: results are appended per (dataset, model) as soon as they are measured, and finished items are
    skipped on re-run. An item that crashed the runtime (e.g. out of RAM) is recorded as such on the next run
    instead of being retried, so one oversized model cannot block the rest."""
    import gc
    device = get_device()
    log = get_logger("stage9", C.PROJECT_ROOT / "logs" / "stage9.log")
    out = ensure_dir(C.PROJECT_ROOT / "reports_stage9")
    save_json(hardware(), out / f"hardware_{device}.json")
    effp, marker = out / f"efficiency_{device}.csv", out / f".efficiency_{device}_in_progress.json"
    done = set()
    if effp.exists():
        prev = pd.read_csv(effp)
        done = set(zip(prev.dataset, prev.model))
    if marker.exists():                                    # the previous run died while measuring this item
        m = load_json(marker)
        if (m["dataset"], m["model"]) not in done:
            _append(effp, [{"dataset": m["dataset"], "model": m["model"],
                            "note": "not measured: the runtime crashed (out of memory) while retraining/measuring"}])
            done.add((m["dataset"], m["model"]))
            log.warning(f"[efficiency] {m['dataset']}/{m['model']} crashed the runtime earlier; recorded and skipped")
        marker.unlink()
    all_threads = os.cpu_count() or 1
    rng = np.random.default_rng(0)
    for ds in datasets or C.RUN_ORDER:
        todo = [m for m in (models or MODELS) if (ds, m) not in done
                and (run_dir(ds, "label", "main", m, "none", 0) / "DONE").exists()]
        todo = sorted(todo, key=lambda m: m == "rf")         # Random Forest (retrained, largest) last
        if not todo and (ds, "preprocessing") in done:
            continue
        d = get_data(ds, "label", "main", 0)
        for model in todo:
            rd = run_dir(ds, "label", "main", model, "none", 0)
            save_json({"dataset": ds, "model": model}, marker)
            rows = []
            try:
                pred = load_predictor(ds, model, d)
                pred.set_threads(all_threads)
                agree = _check(pred, d, rd) if model != "rf" else None
                npar, unit = pred.n_params()
                base = {"dataset": ds, "model": model, "size_count": npar, "size_unit": unit,
                        "size_MB": pred.size_bytes() / 2 ** 20, "prediction_agreement_with_saved": agree,
                        "rf_retrain_seconds": pred.cfg.get("retrained_here_seconds") if model == "rf" else None}
                targets = [("cpu", 1), ("cpu", all_threads)]
                if device == "cuda" and (model.startswith("mlp") or model == "xgb"):
                    targets.append(("cuda", all_threads))
                for dev, nth in targets:
                    pred.to(dev)
                    pred.set_threads(nth)
                    lat, p95 = _latency(pred, d["Xte"], rng)
                    thr, mem = _throughput(pred, d["Xte"])
                    rows.append({**base, "device": dev, "threads": nth, "latency_ms_median": lat,
                                 "latency_ms_p95": p95, "throughput_flows_per_s": thr, "peak_extra_MB": mem})
                pred.to("cpu")
                log.info(f"[efficiency] {ds}/{model} done")
            except Exception as e:
                rows = [{"dataset": ds, "model": model, "note": f"failed: {e}"}]
                log.error(f"[efficiency] {ds}/{model} failed: {e}")
            _append(effp, rows)
            marker.unlink()
            pred = None
            gc.collect()
        if (ds, "preprocessing") not in done:              # preprocessing cost per raw flow (1 thread)
            from .preprocess import load_workset
            feats, _ = load_workset(ds)
            raw = feats.iloc[d["idx_te"][:N_BATCH]][d["pp"].columns]
            t = time.perf_counter()
            d["pp"].transform(raw)
            _append(effp, [{"dataset": ds, "model": "preprocessing", "device": "cpu", "threads": 1,
                            "throughput_flows_per_s": len(raw) / (time.perf_counter() - t)}])
    eff = pd.read_csv(effp)
    tt = training_times(device, log, path=out / f"training_time_{device}.csv")
    return eff, tt


def training_times(device, log, models=None, path=None):
    """Every model retrained once on TIMING_DATASET split 0 on this runtime; appended per model, resumable."""
    import gc
    ds = TIMING_DATASET if TIMING_DATASET in C.RUN_ORDER else C.RUN_ORDER[0]
    done = set(pd.read_csv(path).model) if path is not None and path.exists() else set()
    d = None
    for model in models or MODELS:
        params = best_params(ds, "label", model)
        if params is None or model in done:
            continue
        d = d or get_data(ds, "label", "main", 0)
        dev = device if (model.startswith("mlp") or model == "xgb") else "cpu"
        t = time.perf_counter()
        _, info = fit_model(model, params, d, seed=0, device=dev)
        row = {"dataset": ds, "model": model, "device": dev, "train_seconds": time.perf_counter() - t,
               "n_train": int(len(d["ytr"])),
               "epochs_or_iterations": info.get("epochs_run", info.get("best_iteration"))}
        info = None
        gc.collect()
        if path is not None:
            _append(path, [row])
        log.info(f"[efficiency] training time {ds}/{model} on {dev}: {row['train_seconds']:.1f}s")
    return pd.read_csv(path) if path is not None and path.exists() else pd.DataFrame()

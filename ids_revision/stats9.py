"""Stage 9A: statistical validation from saved outputs only (no retraining).

Unit of analysis: the split. Five (or three) stratified 64/16/20 splits of the same working set share training
rows, so the ordinary paired t-test underestimates the variance of a difference. We use the corrected resampled
t-test of Nadeau & Bengio (2003): t = mean(d) / sqrt((1/J + n_test/n_train) * var(d)), df = J - 1.
The Wilcoxon signed-rank test is not used: with J = 5 pairs its smallest attainable two-sided p is 0.0625.
Holm correction is applied within each family (stated in each table). McNemar's exact test compares the
errors of two models on the same test flows (per split; it concerns accuracy, not macro-F1). Bootstrap CIs:
stratified (class supports fixed) by resampling each confusion-matrix row from its multinomial distribution,
B = 2000, percentile intervals. Practical significance: |difference in macro-F1| >= PRACTICAL (0.01).
"""
import numpy as np
import pandas as pd

from . import config as C
from .runner import run_dir
from .stage8 import holm
from .utils import ensure_dir, load_json, save_csv

PRACTICAL = 0.01
B_BOOT = 2000
BASE_MODELS = ("lr", "dt", "rf", "xgb", "lgbm", "mlp_s", "mlp_s_wide")
STRATS = ("weighted", "focal", "ros", "smote", "bsmote", "smotenc")


def nb_ttest(d, ratio):
    from scipy import stats
    d = np.asarray(d, float)
    J = len(d)
    if J < 2:
        return dict(mean=float(d.mean()) if J else np.nan, sd=np.nan, ci_low=np.nan, ci_high=np.nan, t=np.nan,
                    p=np.nan, n_splits=J)
    var = d.var(ddof=1)
    se = np.sqrt((1 / J + ratio) * var)
    tq = stats.t.ppf(0.975, J - 1)
    t = d.mean() / se if se > 0 else np.nan
    p = 2 * stats.t.sf(abs(t), J - 1) if se > 0 else np.nan
    return dict(mean=float(d.mean()), sd=float(np.sqrt(var)), ci_low=float(d.mean() - tq * se),
                ci_high=float(d.mean() + tq * se), t=float(t), p=float(p), n_splits=J)


def _metric(ds, variant, model, imb, seed, tag="", metric="macro_f1", subset="full"):
    m = load_json(run_dir(ds, "label", variant, model, imb, seed, tag) / "metrics.json")
    return None if m is None else m[subset].get(metric)


def _ratio(ds):
    cfg = load_json(run_dir(ds, "label", "main", "mlp_d", "none", 0) / "config.json")
    return cfg["n_test"] / cfg["n_train"] if cfg else 0.2 / 0.64


def _mcnemar(ds, variant, a, b, seed, tag_a="", tag_b=""):
    from scipy.stats import binomtest
    pa = run_dir(ds, "label", variant, *a, seed, tag_a) / "preds.npz"
    pb = run_dir(ds, "label", variant, *b, seed, tag_b) / "preds.npz"
    if not (pa.exists() and pb.exists()):
        return None
    za, zb = np.load(pa), np.load(pb)
    if not np.array_equal(za["idx_te"], zb["idx_te"]):
        raise RuntimeError(f"{ds} s{seed}: test rows differ between {a} and {b}")
    ca, cb = za["y_pred"] == za["y_true"], zb["y_pred"] == zb["y_true"]
    n01, n10 = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, p


def _family(rows, fam, comparisons, metric="macro_f1", subset="full"):
    """comparisons: list of dicts with ds, variant, a=(model,imb,tag), b=(model,imb,tag), seeds, label_a, label_b."""
    out = []
    for c in comparisons:
        da, db, mc = [], [], []
        for s in c["seeds"]:
            x = _metric(c["ds"], c["variant_a"], c["a"][0], c["a"][1], s, c["a"][2], metric, subset)
            y = _metric(c["ds"], c["variant_b"], c["b"][0], c["b"][1], s, c["b"][2], metric, subset)
            if x is None or y is None:
                continue
            da.append(x)
            db.append(y)
            if c["variant_a"] == c["variant_b"] and subset == "full":
                r = _mcnemar(c["ds"], c["variant_a"], c["a"][:2], c["b"][:2], s, c["a"][2], c["b"][2])
                if r:
                    mc.append(r[2])
        if len(da) < 2:
            continue
        t = nb_ttest(np.array(da) - np.array(db), _ratio(c["ds"]))
        out.append({"family": fam, "dataset": c["ds"], "group": c.get("group", ""), "A": c["label_a"],
                    "B": c["label_b"], "metric": metric, "A_mean": float(np.mean(da)), "B_mean": float(np.mean(db)),
                    "diff_mean": t["mean"], "diff_sd": t["sd"], "ci_low": t["ci_low"], "ci_high": t["ci_high"],
                    "t": t["t"], "p": t["p"], "n_splits": t["n_splits"],
                    "mcnemar_splits_p_lt_0.05": int(np.sum(np.array(mc) < 0.05)) if mc else None,
                    "mcnemar_max_p": float(np.max(mc)) if mc else None})
    df = pd.DataFrame(out)
    if len(df):
        df["p_holm"] = np.nan
        for _, idx in df.groupby(["dataset", "group"]).groups.items():
            df.loc[idx, "p_holm"] = holm(df.loc[idx, "p"].to_numpy())
        df["practically_relevant"] = df["diff_mean"].abs() >= PRACTICAL
        df["significant_holm"] = df["p_holm"] < 0.05
    rows.append(df)


def model_comparisons():
    comps = []
    for ds in C.RUN_ORDER:
        for m in BASE_MODELS:
            comps.append(dict(ds=ds, variant_a="main", variant_b="main", a=(m, "none", ""), b=("mlp_d", "none", ""),
                              seeds=C.SPLIT_SEEDS, label_a=m, label_b="mlp_d", group="vs MLP-D"))
        comps.append(dict(ds=ds, variant_a="main", variant_b="main", a=("mlp_d", "none", ""),
                          b=("mlp_s_wide", "none", ""), seeds=C.SPLIT_SEEDS, label_a="mlp_d",
                          label_b="mlp_s_wide", group="depth at matched size"))
    return comps


def imbalance_comparisons():
    from .imbalance import STRATEGIES
    comps = []
    for ds in C.RUN_ORDER:
        for model in ("lgbm", "mlp_d"):
            for st in STRATEGIES[model]:
                if st == "none":
                    continue
                comps.append(dict(ds=ds, variant_a="main", variant_b="main", a=(model, st, ""), b=(model, "none", ""),
                                  seeds=C.SPLIT_SEEDS, label_a=st, label_b="none", group=model))
    return comps


def ablation_comparisons():
    from .preprocess import VARIANTS, load_workset
    comps = []
    for ds in C.RUN_ORDER:
        kind = load_workset(ds)[1]["kind"]
        for model in ("lgbm", "mlp_d"):
            for v in VARIANTS[kind]:
                if v != "main":
                    comps.append(dict(ds=ds, variant_a=v, variant_b="main", a=(model, "none", ""),
                                      b=(model, "none", ""), seeds=(0, 1, 2), label_a=v, label_b="main", group=model))
    return comps


def fs_comparisons():
    from .stage8 import FS_PERCENTS, FS_SEEDS
    return [dict(ds=ds, variant_a=f"fs{k}", variant_b="main", a=("mlp_d", "none", "fs"), b=("mlp_d", "none", ""),
                 seeds=FS_SEEDS, label_a=f"top {k} %", label_b="all", group="mlp_d") for ds in C.RUN_ORDER
            for k in FS_PERCENTS]


def run_tests():
    rows = []
    _family(rows, "models", model_comparisons())
    _family(rows, "imbalance", imbalance_comparisons())
    _family(rows, "shortcut_ablation", ablation_comparisons())
    _family(rows, "feature_selection", fs_comparisons())
    df = pd.concat([r for r in rows if len(r)], ignore_index=True) if any(len(r) for r in rows) else pd.DataFrame()
    return df


# ------------------------------------------------------------------ bootstrap
def _f1_from_cm(cm):
    """cm: (..., K, K) rows = true. Per-class F1 with 0 when undefined (sklearn zero_division=0)."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype(float)
    fp = cm.sum(-2) - tp
    fn = cm.sum(-1) - tp
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)


def bootstrap_cm(cm, B=B_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    cm = np.asarray(cm, int)
    K = len(cm)
    out = np.zeros((B, K, K), np.int64)
    for k in range(K):
        n = cm[k].sum()
        if n:
            out[:, k, :] = rng.multinomial(n, cm[k] / n, size=B)
    return out


def bootstrap_run(d, n_rare=3, B=B_BOOT):
    cmf = d / "confusion.csv"
    if not cmf.exists():
        return None
    cmdf = pd.read_csv(cmf, index_col=0)
    cm = cmdf.to_numpy()
    classes = list(cmdf.index)
    support = cm.sum(1)
    present = support > 0
    point = _f1_from_cm(cm)
    bs = _f1_from_cm(bootstrap_cm(cm, B))
    macro = bs[:, present].mean(1)
    rare = np.argsort(np.where(present, support, np.inf))[:n_rare]
    r = {"macro_f1": float(point[present].mean()), "macro_f1_ci_low": float(np.percentile(macro, 2.5)),
         "macro_f1_ci_high": float(np.percentile(macro, 97.5))}
    for i, k in enumerate(rare):
        r[f"rare{i + 1}_class"] = classes[k]
        r[f"rare{i + 1}_support"] = int(support[k])
        r[f"rare{i + 1}_f1"] = float(point[k])
        r[f"rare{i + 1}_f1_ci_low"] = float(np.percentile(bs[:, k], 2.5))
        r[f"rare{i + 1}_f1_ci_high"] = float(np.percentile(bs[:, k], 97.5))
    return r


def run_bootstrap():
    rows = []
    for ds in C.RUN_ORDER:
        for seed in C.SPLIT_SEEDS:
            todo = [(m, "none") for m in BASE_MODELS + ("mlp_d",)] + \
                   [(m, s) for m in ("lgbm", "mlp_d") for s in STRATS]
            for model, imb in todo:
                d = run_dir(ds, "label", "main", model, imb, seed)
                r = bootstrap_run(d)
                if r is None:
                    continue
                met = load_json(d / "metrics.json")
                if met and abs(met["full"]["macro_f1"] - r["macro_f1"]) > 1e-9:
                    raise RuntimeError(f"{d}: confusion matrix does not reproduce the saved macro-F1")
                rows.append({"dataset": ds, "model": model, "imbalance": imb, "seed": seed, **r})
    return pd.DataFrame(rows)


def run_statistics():
    out = ensure_dir(C.PROJECT_ROOT / "reports_stage9")
    t = run_tests()
    save_csv(t, out / "T9_tests.csv")
    b = run_bootstrap()
    save_csv(b, out / "T9_bootstrap_ci.csv")
    from .stage8 import factorial_runs, factorial_effects
    fr = factorial_runs()
    if len(fr):
        save_csv(pd.concat([factorial_effects(fr, r) for r in ("macro_f1", "rare3_f1", "balanced_accuracy")],
                           ignore_index=True), out / "T9_factorial_effects.csv")
    print(f"tests: {len(t)} comparisons; bootstrap: {len(b)} runs; factorial runs: {len(fr)}")
    return t, b

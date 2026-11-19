"""Stage 4.5: exploratory and integrity analysis of the working set.

Nothing here is fitted for later use. The single-feature screen uses labels, but only to rank
features for the planned shortcut ablation (cross-validated, depth-limited trees); it never
selects model inputs. Feature selection for modelling happens inside training folds (Stage 5).
"""
import ipaddress
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from .utils import load_json, save_csv, save_fig, save_json

# reference palette (validated light-mode slots 1-2), recessive ink and grid
BLUE, ORANGE, INK, INK2, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e6e5e0"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _ip_to_int(s):
    try:
        return float(int(ipaddress.IPv4Address(str(s).strip())))
    except Exception:
        return np.nan


def _stratified_sample(y, per_class, seed):
    rng = np.random.default_rng(seed)
    idx = []
    for c in np.unique(y):
        m = np.flatnonzero(y == c)
        idx.append(m if len(m) <= per_class else rng.choice(m, per_class, replace=False))
    return np.sort(np.concatenate(idx))


def run_eda(spec, root, schema, logger):
    root = Path(root)
    rep, fig = root / "reports", root / "figures"
    feats = pd.read_parquet(root / "workset" / "features.parquet")
    y = feats["label"].to_numpy().astype(str)
    cand = schema["candidate_features"]
    X = feats[cand]

    # ---- 1. feature summary on the working set
    role = {c: "main" for c in cand}
    for c in schema["ablation_drop_cols"]:
        role[c] = "main+ablation"
    for c in schema["id_like_cols"]:
        role[c] = "identifier-like (excluded from main space)"
    integ = pd.read_csv(rep / "T_full_feature_integrity.csv").set_index("feature")
    summ = pd.DataFrame({
        "feature": cand,
        "role": [role[c] for c in cand],
        "declared_categorical": [c in schema["categorical_cols"] for c in cand],
        "n_unique": [X[c].nunique() for c in cand],
        "min": X.min().values, "median": X.median().values, "max": X.max().values,
        "mean": X.mean().values, "std": X.std().values, "skew": X.skew().values,
        "pct_zero": (100 * (X == 0).mean()).values,
        "integer_valued": [bool(np.all(np.mod(X[c].to_numpy(), 1) == 0)) for c in cand],
    })
    summ["constant"] = summ["n_unique"] <= 1
    summ["near_constant(>99.9%_one_value)"] = [
        X[c].value_counts(normalize=True).iloc[0] > 0.999 for c in cand]
    summ = summ.merge(integ[["n_nan", "n_inf", "n_nonnumeric", "n_negative"]].add_suffix("_full_raw"),
                      left_on="feature", right_index=True, how="left")
    save_csv(summ, rep / "T_workset_feature_summary.csv")

    # ---- 2. Spearman correlation in main space B
    space_b = [c for c in schema["space_B"] if X[c].nunique() > 1]
    rng = np.random.default_rng(C.WORKSET_SEED)
    srows = rng.choice(len(X), size=min(C.CORR_SAMPLE, len(X)), replace=False)
    corr = X.iloc[srows][space_b].rank().corr()
    pairs = []
    for i, a in enumerate(space_b):
        for b in space_b[i + 1:]:
            r = corr.loc[a, b]
            if abs(r) >= 0.95:
                pairs.append((a, b, r))
    save_csv(pd.DataFrame(pairs, columns=["feature_a", "feature_b", "spearman_rho"])
             .sort_values("spearman_rho", key=np.abs, ascending=False), rep / "T_high_correlation_pairs.csv")
    save_csv(corr, rep / "T_spearman_matrix_spaceB.csv", index=True)

    # ---- 3. single-feature shortcut screen (incl. meta columns that are never model inputs)
    screen_cols = {c: X[c] for c in cand}
    meta_path = root / "workset" / "meta.parquet"
    if meta_path.exists():
        meta = pd.read_parquet(meta_path)
        if not np.array_equal(meta["row_id"].to_numpy(), feats["row_id"].to_numpy()):
            raise RuntimeError("meta.parquet is not aligned with features.parquet")
        for c in schema["meta_cols"]:
            v = pd.to_numeric(meta[c], errors="coerce")
            if v.isna().mean() > 0.5:          # IP strings -> integer address
                v = meta[c].map(_ip_to_int)
            screen_cols[f"[meta] {c}"] = v
    sidx = _stratified_sample(y, C.EDA_SAMPLE_PER_CLASS, C.WORKSET_SEED)
    ys = y[sidx]
    n_splits = int(min(3, pd.Series(ys).value_counts().min()))
    cv = StratifiedKFold(n_splits=max(n_splits, 2), shuffle=True, random_state=C.WORKSET_SEED)
    base = cross_val_score(DummyClassifier(strategy="stratified", random_state=0),
                           np.zeros((len(sidx), 1)), ys, cv=cv, scoring="f1_macro").mean()
    rows = []
    for name, series in screen_cols.items():
        v = series.to_numpy().astype(float)[sidx].reshape(-1, 1)
        v = np.where(np.isfinite(v), v, -1.0)
        tree = DecisionTreeClassifier(max_depth=C.SCREEN_TREE_DEPTH, class_weight="balanced", random_state=0)
        s = cross_val_score(tree, v, ys, cv=cv, scoring="f1_macro")
        group = ("meta (never an input)" if name.startswith("[meta]") else
                 "ablation" if name in schema["ablation_drop_cols"] else
                 "identifier-like" if name in schema["id_like_cols"] else "main")
        rows.append((name, group, s.mean(), s.std()))
    scr = pd.DataFrame(rows, columns=["feature", "group", "macroF1_cv_mean", "macroF1_cv_sd"]) \
        .sort_values("macroF1_cv_mean", ascending=False).reset_index(drop=True)
    scr["chance_macroF1"] = base
    save_csv(scr, rep / "T_single_feature_screen.csv")

    # ---- figures
    flow = pd.read_csv(rep / "T_class_flow.csv").sort_values("raw_rows")
    h = max(2.5, 0.28 * len(flow) + 1)
    f, ax = plt.subplots(figsize=(7, h))
    yy = np.arange(len(flow))
    ax.barh(yy + 0.2, flow["raw_rows"], height=0.38, color=BLUE, label="Raw rows")
    ax.barh(yy - 0.2, flow["working_set_rows"].clip(lower=0.8), height=0.38, color=ORANGE,
            label="Working-set rows (deduplicated, capped)")
    ax.set_xscale("log")
    ax.set_yticks(yy, flow["class"], color=INK)
    ax.set_xlabel("Number of flows (log scale)", color=INK2)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _style(ax)
    ax.set_title(f"{spec['name']}: class distribution", color=INK, fontsize=10, loc="left")
    save_fig(f, fig / "F_class_distribution", C.FIG_DPI)
    plt.close(f)

    f, ax = plt.subplots(figsize=(7, h))
    ax.barh(yy, flow["duplicate_rate_pct"], color=BLUE, height=0.6)
    for i, v in enumerate(flow["duplicate_rate_pct"]):
        ax.text(v, i, f" {v:.1f}%", va="center", fontsize=7, color=INK2)
    ax.set_yticks(yy, flow["class"], color=INK)
    ax.set_xlabel("Exact duplicate rows removed (% of raw class rows)", color=INK2)
    _style(ax)
    ax.set_title(f"{spec['name']}: exact duplicates by class", color=INK, fontsize=10, loc="left")
    save_fig(f, fig / "F_duplicate_rate", C.FIG_DPI)
    plt.close(f)

    top = scr.head(25).iloc[::-1]
    f, ax = plt.subplots(figsize=(7, max(3, 0.26 * len(top) + 1)))
    colors = [ORANGE if g != "main" else BLUE for g in top["group"]]
    ax.barh(np.arange(len(top)), top["macroF1_cv_mean"], color=colors, height=0.6)
    ax.axvline(base, color=INK2, linestyle="--", linewidth=1)
    ax.text(base, len(top) - 0.4, " chance", fontsize=7, color=INK2)
    ax.set_yticks(np.arange(len(top)), [f"{n}  ({g})" if g != "main" else n for n, g in
                                        zip(top["feature"], top["group"])], color=INK, fontsize=7)
    ax.set_xlabel("Macro-F1 using this single feature (3-fold CV, depth-limited tree)", color=INK2)
    ax.set_xlim(0, 1)
    _style(ax)
    ax.set_title(f"{spec['name']}: single-feature separability (top 25)", color=INK, fontsize=10, loc="left")
    save_fig(f, fig / "F_single_feature_screen", C.FIG_DPI)
    plt.close(f)

    out = dict(n_working_rows=len(feats), n_candidate_features=len(cand),
               constant_features=summ.loc[summ.constant, "feature"].tolist(),
               near_constant_features=summ.loc[summ["near_constant(>99.9%_one_value)"], "feature"].tolist(),
               n_high_corr_pairs=len(pairs), chance_macroF1=float(base),
               top10_single_feature=scr.head(10)[["feature", "group", "macroF1_cv_mean"]].to_dict("records"))
    save_json(out, rep / "eda_summary.json")
    logger.info(f"[eda] done: {len(pairs)} highly correlated pairs; top single feature = "
                f"{scr.iloc[0]['feature']} ({scr.iloc[0]['macroF1_cv_mean']:.3f})")
    return out

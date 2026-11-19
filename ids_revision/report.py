"""Figures and tables generated ONLY from saved outputs (Stage 4-6 files and run results).

Everything is written to <PROJECT_ROOT>/paper/{tables,figures}. Re-running regenerates every file from the
current results, so tables and figures can never drift from the data. Values are means ± SD over splits;
the number of splits behind every value is reported. Statistical tests belong to Stage 9 and are not here.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from . import config as C
from .models import MODELS
from .utils import ensure_dir, load_json, save_csv, save_fig

# validated reference palette (categorical slots 1-8), recessive ink and grid
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#52514e"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
MODEL_LABEL = {"lr": "LR", "dt": "DT", "rf": "RF", "xgb": "XGBoost", "lgbm": "LightGBM",
               "mlp_s": "MLP-S", "mlp_s_wide": "MLP-S-wide", "mlp_d": "MLP-D"}
SHORT = {"NF-UNSW-NB15-v3": "UNSW-NB15", "NF-BoT-IoT-v3": "BoT-IoT", "NF-ToN-IoT-v3": "ToN-IoT",
         "CICIoT2023": "CICIoT2023"}


def _style(ax, grid_axis="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _pm(g):
    return g.mean(), g.std(ddof=1) if len(g) > 1 else 0.0, len(g)


def _fmt(m, s, n, d=4):
    return f"{m:.{d}f} ± {s:.{d}f}" + ("" if n == 5 else f" (n={n})")


# ------------------------------------------------------------------ tables
def table_datasets():
    rows = []
    for name in C.RUN_ORDER:
        root = C.PROJECT_ROOT / "datasets" / name
        ds, sch = load_json(root / "reports" / "dedup_summary.json"), load_json(root / "schema.json")
        if ds is None:
            continue
        fl = load_json(root / "preproc" / "main" / "s0" / "fit_log.json") or {}
        flow = pd.read_csv(root / "reports" / "T_class_flow.csv")
        flow = flow[~flow["status"].str.startswith(("INVALID", "EXCLUDED"))]
        rows.append({"Dataset": SHORT[name], "Raw flows": ds["n_raw_rows"], "Invalid rows removed": ds["n_bad_rows"],
                     "Exact duplicates removed": ds["n_exact_duplicates_removed"],
                     "Unique flows": ds["n_unique_rows"], "Ambiguous unique flows": ds["n_ambiguous_unique_rows"],
                     "Working set": ds["n_working_set"], "Classes": len(flow),
                     "Input features": sch["n_space_B"], "Encoded features (split 0)": fl.get("n_output_features"),
                     "Imbalance ratio (working set)": round(ds["imbalance_ratio_working"], 1),
                     "Smallest class (unique flows)": f"{flow.sort_values('unique_rows').iloc[0]['class']} "
                                                       f"({int(flow['unique_rows'].min()):,})"})
    t = pd.DataFrame(rows)
    return t


def table_class_partitions():
    out = []
    for name in C.RUN_ORDER:
        root = C.PROJECT_ROOT / "datasets" / name
        flow = pd.read_csv(root / "reports" / "T_class_flow.csv")
        sp = pd.read_csv(root / "reports" / "T_split_class_counts.csv")
        flow = flow[flow["working_set_rows"] > 0]
        m = flow.merge(sp[["class", "s0_train", "s0_val", "s0_test"]], on="class", how="left")
        m.insert(0, "dataset", SHORT[name])
        out.append(m[["dataset", "class", "raw_rows", "removed_exact_duplicates", "unique_rows",
                      "ambiguous_unique_rows", "working_set_rows", "s0_train", "s0_val", "s0_test"]])
    return pd.concat(out, ignore_index=True)


def _runs():
    p = C.PROJECT_ROOT / "results" / "summary_runs.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    df["tag"] = df["tag"].fillna("")
    return df


def table_baselines(df, subset="full"):
    b = df[(df.tag == "") & (df.variant == "main") & (df.subset == subset) & (df.imbalance == "none")]
    if b.empty:
        return pd.DataFrame()
    mets = ["macro_f1", "weighted_f1", "balanced_accuracy", "mcc", "binary_FPR", "binary_FNR"]
    rows = []
    for (ds, task, model, imb), g in b.groupby(["dataset", "task", "model", "imbalance"]):
        r = {"Dataset": SHORT.get(ds, ds), "Task": task, "Model": MODEL_LABEL.get(model, model), "Imbalance": imb}
        for m in mets:
            if m in g:
                r[m] = _fmt(*_pm(g[m].dropna()))
        r["splits"] = g["seed"].nunique()
        rows.append(r)
    t = pd.DataFrame(rows)
    order = {MODEL_LABEL[m]: i for i, m in enumerate(MODELS)}
    return t.sort_values(["Dataset", "Task", "Model", "Imbalance"], key=lambda s: s.map(order) if s.name == "Model" else s)


def table_ablation(df, cn=None):
    a = df[(df.tag == "") & (df.model.isin(["lgbm", "mlp_d"])) & (df.imbalance == "none") & (df.task == "label")
           & (df.seed.isin([0, 1, 2]))]
    if a.empty:
        return pd.DataFrame()
    rows = []
    for (ds, model, var), g in a.groupby(["dataset", "model", "variant"]):
        r = {"Dataset": SHORT.get(ds, ds), "Model": MODEL_LABEL[model], "Variant": var}
        for sub in ("full", "unambiguous"):
            x = g[g.subset == sub]["macro_f1"].dropna()
            if len(x):
                r[f"macro-F1 {sub}"] = _fmt(*_pm(x))
        if cn is not None and len(cn):
            x = cn[(cn.dataset == ds) & (cn.model == model) & (cn.variant == var)]["macro_f1_common_novel"].dropna()
            if len(x):
                r["macro-F1 common novel"] = _fmt(*_pm(x))
        main = a[(a.dataset == ds) & (a.model == model) & (a.variant == "main") & (a.subset == "full")]
        mine = g[g.subset == "full"]
        j = mine.merge(main[["seed", "macro_f1"]], on="seed", suffixes=("", "_main"))
        if len(j):
            d = j["macro_f1"] - j["macro_f1_main"]
            r["Δ vs main (full)"] = _fmt(*_pm(d))
        r["splits"] = mine["seed"].nunique()
        rows.append(r)
    return pd.DataFrame(rows)


def table_per_class(model="mlp_d", imb="none"):
    out = []
    for name in C.RUN_ORDER:
        base = C.PROJECT_ROOT / "results" / name / "label" / "main" / f"{model}__{imb}"
        frames = []
        for s in sorted(base.glob("s*")):
            if (s / "DONE").exists():
                t = pd.read_csv(s / "per_class.csv")
                frames.append(t[t.subset == "full"].assign(seed=s.name))
        if not frames:
            continue
        t = pd.concat(frames)
        g = t.groupby("class")
        r = pd.DataFrame({"support (mean)": g["support"].mean().round(0),
                          "precision": g["precision"].agg(lambda x: _fmt(*_pm(x), d=3)),
                          "recall": g["recall"].agg(lambda x: _fmt(*_pm(x), d=3)),
                          "F1": g["f1"].agg(lambda x: _fmt(*_pm(x), d=3)),
                          "FN (sum over splits)": g["FN"].sum()}).reset_index()
        r.insert(0, "dataset", SHORT[name])
        out.append(r.sort_values("support (mean)"))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def table_hpo():
    rows = []
    for name in C.RUN_ORDER:
        for m in MODELS:
            j = load_json(C.PROJECT_ROOT / "hpo" / name / "label" / f"{m}_best.json")
            if j:
                rows.append({"Dataset": SHORT[name], "Model": MODEL_LABEL[m], "Trials": j["n_trials"],
                             "Validation macro-F1 (split 0)": round(j["val_macro_f1"], 4),
                             "Selected hyperparameters": json.dumps(j["params"])})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures
def fig_class_distribution(fdir):
    names = [n for n in C.RUN_ORDER if (C.PROJECT_ROOT / "datasets" / n / "reports" / "T_class_flow.csv").exists()]
    if not names:
        return
    fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 6.5), squeeze=False)
    for ax, name in zip(axes[0], names):
        f = pd.read_csv(C.PROJECT_ROOT / "datasets" / name / "reports" / "T_class_flow.csv")
        f = f[f["working_set_rows"] > 0].sort_values("raw_rows")
        y = np.arange(len(f))
        ax.barh(y + 0.2, f["raw_rows"], height=0.38, color=PALETTE[0], label="Raw")
        ax.barh(y - 0.2, f["working_set_rows"], height=0.38, color=PALETTE[1], label="Working set")
        ax.set_xscale("log")
        ax.set_xlim(left=1)                                      # common baseline: bars start at 1 flow
        ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_yticks(y, f["class"], fontsize=6 if len(f) > 15 else 8, color=INK)
        ax.set_title(SHORT[name], fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Flows (log scale)", fontsize=8, color=INK2)
        _style(ax)
    axes[0][0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    save_fig(fig, fdir / "Fig_class_distribution", C.FIG_DPI)
    plt.close(fig)


def fig_ablation(df, fdir, cn=None):
    a = df[(df.tag == "") & (df.model.isin(["lgbm", "mlp_d"])) & (df.imbalance == "none") & (df.task == "label")
           & df.seed.isin([0, 1, 2]) & (df.subset == "full")]
    if cn is not None and len(cn):
        a = pd.concat([a, cn.rename(columns={"macro_f1_common_novel": "macro_f1"}).assign(subset="novel")])
    if a.empty:
        return
    dsets = [d for d in C.RUN_ORDER if d in set(a.dataset)]
    fig, axes = plt.subplots(len(dsets), 2, figsize=(8, 2.0 * len(dsets) + 0.6), squeeze=False)
    for i, ds in enumerate(dsets):
        for j, model in enumerate(["lgbm", "mlp_d"]):
            ax = axes[i][j]
            g = a[(a.dataset == ds) & (a.model == model)]
            vars_ = [v for v in ["main", "all_ports", "no_dst", "no_ports", "no_ttl", "no_artefact"] if v in set(g.variant)][::-1]
            for k, sub in enumerate(["full", "novel"]):
                s = g[g.subset == sub].groupby("variant")["macro_f1"].agg(["mean", "std"]).reindex(vars_)
                ax.errorbar(s["mean"], np.arange(len(vars_)) + (0.15 if k else -0.15), xerr=s["std"].fillna(0),
                            fmt="o", ms=5, color=PALETTE[k], ecolor=PALETTE[k], elinewidth=1.2, capsize=2,
                            label="Full test" if k == 0 else "Common novel test flows")
            ax.set_yticks(np.arange(len(vars_)), vars_, fontsize=7, color=INK)
            ax.set_title(f"{SHORT[ds]} – {MODEL_LABEL[model]}", fontsize=8, color=INK, loc="left")
            _style(ax)
            if i == len(dsets) - 1:
                ax.set_xlabel("Macro-F1 (mean ± SD, splits 0-2)", fontsize=8, color=INK2)
    axes[0][0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save_fig(fig, fdir / "Fig_shortcut_ablation", C.FIG_DPI)
    plt.close(fig)


def fig_baselines(df, fdir):
    b = df[(df.tag == "") & (df.variant == "main") & (df.subset == "full") & (df.task == "label")]
    if b.empty:
        return
    dsets = [d for d in C.RUN_ORDER if d in set(b.dataset)]
    fig, axes = plt.subplots(1, len(dsets), figsize=(3.4 * len(dsets), 3.6), squeeze=False, sharey=True)
    models = [m for m in MODELS if m in set(b.model)]
    for ax, ds in zip(axes[0], dsets):
        g = b[b.dataset == ds]
        s = g[g.imbalance == "none"].groupby("model")["macro_f1"].agg(["mean", "std"]).reindex(models)
        ax.errorbar(s["mean"], np.arange(len(models)), xerr=s["std"].fillna(0), fmt="o", ms=5, color=PALETTE[0],
                    ecolor=PALETTE[0], elinewidth=1.2, capsize=2)
        ax.set_yticks(np.arange(len(models)), [MODEL_LABEL[m] for m in models], fontsize=8, color=INK)
        ax.set_title(SHORT[ds], fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Macro-F1 (mean ± SD)", fontsize=8, color=INK2)
        _style(ax)
    fig.tight_layout()
    save_fig(fig, fdir / "Fig_baselines_macroF1", C.FIG_DPI)
    plt.close(fig)


def fig_confusion(fdir, model="mlp_d", imb="none", seed=0):
    for name in C.RUN_ORDER:
        p = C.PROJECT_ROOT / "results" / name / "label" / "main" / f"{model}__{imb}" / f"s{seed}" / "confusion.csv"
        if not p.exists():
            continue
        cm = pd.read_csv(p, index_col=0)
        norm = cm.div(cm.sum(1).replace(0, np.nan), axis=0).fillna(0)
        K = len(cm)
        fig, ax = plt.subplots(figsize=(max(4, 0.32 * K + 2), max(3.5, 0.32 * K + 1.5)))
        im = ax.imshow(norm.values, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(K), cm.columns, rotation=90, fontsize=6 if K > 15 else 8)
        ax.set_yticks(range(K), cm.index, fontsize=6 if K > 15 else 8)
        if K <= 12:
            for i in range(K):
                for j in range(K):
                    v = norm.values[i, j]
                    if v >= 0.005:
                        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                                color="white" if v > 0.6 else INK)
        ax.set_xlabel("Predicted class", fontsize=8, color=INK2)
        ax.set_ylabel("True class", fontsize=8, color=INK2)
        ax.set_title(f"{SHORT[name]} – {MODEL_LABEL[model]} (split {seed}, row-normalised)", fontsize=8,
                     color=INK, loc="left")
        fig.colorbar(im, ax=ax, fraction=0.04)
        fig.tight_layout()
        save_fig(fig, fdir / f"Fig_confusion_{SHORT[name]}_{model}", C.FIG_DPI)
        plt.close(fig)


def fig_training_curves(fdir, model="mlp_d", imb="none"):
    names = [n for n in C.RUN_ORDER
             if (C.PROJECT_ROOT / "results" / n / "label" / "main" / f"{model}__{imb}" / "s0" / "history.csv").exists()]
    if not names:
        return
    fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 2.8), squeeze=False)
    for ax, name in zip(axes[0], names):
        for k, s in enumerate(range(5)):
            p = C.PROJECT_ROOT / "results" / name / "label" / "main" / f"{model}__{imb}" / f"s{s}" / "history.csv"
            if p.exists():
                h = pd.read_csv(p)
                ax.plot(h["epoch"], h["val_macro_f1"], color=PALETTE[0], alpha=0.35 + 0.13 * k, linewidth=1.5)
        ax.set_title(SHORT[name], fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Epoch", fontsize=8, color=INK2)
        _style(ax, "y")
    axes[0][0].set_ylabel(f"Validation macro-F1 ({MODEL_LABEL[model]}, one line per split)", fontsize=7, color=INK2)
    fig.tight_layout()
    save_fig(fig, fdir / f"Fig_training_curves_{model}", C.FIG_DPI)
    plt.close(fig)


def table_natural(nat):
    rows = []
    for (ds, task, model, imb, prior), g in nat.groupby(["dataset", "task", "model", "imbalance", "prior"]):
        r = {"Dataset": SHORT.get(ds, ds), "Task": task, "Model": MODEL_LABEL.get(model, model), "Imbalance": imb,
             "Reference mix": prior}
        for m in ("accuracy", "macro_f1", "weighted_f1", "attack_precision", "benign_precision"):
            if m in g:
                r[m] = _fmt(*_pm(g[m].dropna()))
        rows.append(r)
    return pd.DataFrame(rows)


def table_naive(nv):
    rows = []
    for (ds, model), g in nv.groupby(["dataset", "model"]):
        rows.append({"Dataset": SHORT.get(ds, ds), "Model": MODEL_LABEL[model],
                     "Naive: test flows with exact copy in training": _fmt(*_pm(g["naive_test_share_with_exact_copy_in_train"]), d=3),
                     "Naive macro-F1 (full test)": _fmt(*_pm(g["naive_full_macro_f1"])),
                     "Naive macro-F1 (novel test flows)": _fmt(*_pm(g["naive_novel_macro_f1"].dropna())),
                     "Deduplicated macro-F1": _fmt(*_pm(g["dedup_full_macro_f1"].dropna())),
                     "Inflation (naive − deduplicated)": _fmt(*_pm(g["inflation_macro_f1"].dropna())),
                     "splits": g["seed"].nunique()})
    return pd.DataFrame(rows)


def fig_naive(nv, fdir):
    if nv.empty:
        return
    dsets = [d for d in C.RUN_ORDER if d in set(nv.dataset)]
    fig, axes = plt.subplots(1, 2, figsize=(8, 0.6 * len(dsets) + 1.6), squeeze=False, sharey=True)
    for ax, model in zip(axes[0], ["lgbm", "mlp_d"]):
        g = nv[nv.model == model]
        for k, (col, lab) in enumerate([("dedup_full_macro_f1", "Deduplicated protocol"),
                                        ("naive_full_macro_f1", "Naive protocol (duplicates kept)")]):
            s = g.groupby("dataset")[col].agg(["mean", "std"]).reindex(dsets)
            ax.errorbar(s["mean"], np.arange(len(dsets)) + (0.12 if k else -0.12), xerr=s["std"].fillna(0), fmt="o",
                        ms=5, color=PALETTE[k], ecolor=PALETTE[k], capsize=2, elinewidth=1.2, label=lab)
        ax.set_yticks(np.arange(len(dsets)), [SHORT[d] for d in dsets], fontsize=8, color=INK)
        ax.set_title(MODEL_LABEL[model], fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Test macro-F1 (mean ± SD, splits 0-2)", fontsize=8, color=INK2)
        _style(ax)
    axes[0][0].legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    save_fig(fig, fdir / "Fig_naive_vs_dedup", C.FIG_DPI)
    plt.close(fig)


STRAT_LABEL = {"none": "No handling", "weighted": "Class-weighted", "focal": "Focal loss", "ros": "Random oversampling",
               "smote": "SMOTE", "bsmote": "Borderline-SMOTE", "smotenc": "SMOTENC"}


def table_imbalance(im):
    rows = []
    for (ds, model, strat), g in im.groupby(["dataset", "model", "imbalance"]):
        r = {"Dataset": SHORT.get(ds, ds), "Model": MODEL_LABEL[model], "Strategy": STRAT_LABEL.get(strat, strat)}
        for c, lab in [("macro_f1", "Macro-F1"), ("delta_macro_f1", "Δ macro-F1 vs none"),
                       ("rare_recall", "Rare-class recall"), ("delta_rare_recall", "Δ rare recall vs none"),
                       ("rare_precision", "Rare-class precision"), ("benign_FPR", "Benign FPR"),
                       ("delta_benign_FPR", "Δ benign FPR vs none")]:
            x = g[c].dropna()
            if len(x):
                r[lab] = _fmt(*_pm(x))
        r["Synthetic rows (mean)"] = int(g["n_synthetic"].mean())
        inv = g["synthetic_invalid_share"].dropna()
        r["Invalid synthetic rows"] = f"{100 * inv.mean():.1f}%" if len(inv) else "-"
        r["Rare classes"] = g["rare_classes"].iloc[0]
        r["splits"] = g["seed"].nunique()
        rows.append(r)
    t = pd.DataFrame(rows)
    order = {STRAT_LABEL[k]: i for i, k in enumerate(STRAT_LABEL)}
    return t.sort_values(["Dataset", "Model", "Strategy"], key=lambda s: s.map(order) if s.name == "Strategy" else s)


def fig_imbalance(im, fdir):
    if im.empty:
        return
    dsets = [d for d in C.RUN_ORDER if d in set(im.dataset)]
    strats = [s for s in STRAT_LABEL if s in set(im.imbalance)]
    fig, axes = plt.subplots(2, len(dsets), figsize=(3.3 * len(dsets), 6.2), squeeze=False, sharey="row")
    for j, ds in enumerate(dsets):
        for i, (col, ylab) in enumerate([("macro_f1", "Macro-F1"), ("rare_recall", "Recall, 3 rarest classes")]):
            ax = axes[i][j]
            for k, model in enumerate(["lgbm", "mlp_d"]):
                s = im[(im.dataset == ds) & (im.model == model)].groupby("imbalance")[col].agg(["mean", "std"]).reindex(strats)
                ax.errorbar(np.arange(len(strats)) + (0.12 if k else -0.12), s["mean"], yerr=s["std"].fillna(0), fmt="o",
                            ms=5, color=PALETTE[k], ecolor=PALETTE[k], capsize=2, elinewidth=1.2, label=MODEL_LABEL[model])
            ax.set_xticks(np.arange(len(strats)), [STRAT_LABEL[s] for s in strats], rotation=45, ha="right", fontsize=7)
            if i == 0:
                ax.set_title(SHORT[ds], fontsize=9, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel(ylab, fontsize=8, color=INK2)
            _style(ax, "y")
    axes[0][0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save_fig(fig, fdir / "Fig_imbalance_strategies", C.FIG_DPI)
    plt.close(fig)


def build_figures_tables():
    from .runner import collect_results
    collect_results()
    tdir = ensure_dir(C.PROJECT_ROOT / "paper" / "tables")
    fdir = ensure_dir(C.PROJECT_ROOT / "paper" / "figures")
    df = _runs()
    made = {}
    for name, fn in [("Table_datasets", table_datasets), ("Table_class_partitions", table_class_partitions),
                     ("Table_hpo", table_hpo)]:
        t = fn()
        if len(t):
            save_csv(t, tdir / f"{name}.csv")
            made[name] = len(t)
    from .posthoc import (table_ablation_common_novel, table_imbalance_runs, table_naive_decomposition,
                          table_naive_vs_dedup, table_natural_distribution, table_synthetic_overlap)
    cn = table_ablation_common_novel() if len(df) else None
    nat = table_natural_distribution() if len(df) else pd.DataFrame()
    nv = table_naive_vs_dedup() if len(df) else pd.DataFrame()
    nd = table_naive_decomposition() if len(nv) else pd.DataFrame()
    if len(nd):
        agg = nd.groupby(["dataset", "model", "group"]).agg(
            share_of_test=("share_of_test", "mean"), accuracy=("accuracy", "mean"), macro_f1=("macro_f1", "mean"),
            rarest_class=("rarest_class", "first"), rarest_class_n=("rarest_class_n", "mean"),
            rarest_class_recall=("rarest_class_recall", "mean"), splits=("seed", "nunique")).reset_index()
        agg["dataset"] = agg["dataset"].map(SHORT).fillna(agg["dataset"])
        save_csv(agg.round(4), tdir / "Table_naive_decomposition.csv")
        made["Table_naive_decomposition"] = len(agg)
    im = table_imbalance_runs() if len(df) else pd.DataFrame()
    im7 = im[im.groupby(["dataset", "model"])["imbalance"].transform("nunique") > 1] if len(im) else im
    if len(im7):
        save_csv(table_imbalance(im7), tdir / "Table_imbalance_strategies.csv")
        made["Table_imbalance_strategies"] = int(len(im7))
        fig_imbalance(im7, fdir)
    so = table_synthetic_overlap() if len(df) else pd.DataFrame()
    if len(so):
        so2 = so.copy()
        so2["dataset"] = so2["dataset"].map(SHORT).fillna(so2["dataset"])
        save_csv(so2, tdir / "Table_synthetic_overlap_split0.csv")
        made["Table_synthetic_overlap_split0"] = len(so2)
    df = df[~df.dataset.astype(str).str.endswith("__naive")] if len(df) else df
    if len(df):
        for name, t in [("Table_baselines_full_test", table_baselines(df, "full")),
                        ("Table_baselines_unambiguous_test", table_baselines(df, "unambiguous")),
                        ("Table_shortcut_ablation", table_ablation(df, cn)),
                        ("Table_natural_distribution", table_natural(nat) if len(nat) else pd.DataFrame()),
                        ("Table_naive_vs_dedup", table_naive(nv) if len(nv) else pd.DataFrame()),
                        ("Table_per_class_mlp_d", table_per_class("mlp_d")),
                        ("Table_per_class_lgbm", table_per_class("lgbm"))]:
            if len(t):
                save_csv(t, tdir / f"{name}.csv")
                made[name] = len(t)
        sh = df[(df.tag == "shuffled") & (df.subset == "full")]
        if len(sh):
            save_csv(sh[["dataset", "macro_f1", "accuracy", "balanced_accuracy"]], tdir / "Table_label_shuffle.csv")
            made["Table_label_shuffle"] = len(sh)
    fig_class_distribution(fdir)
    if len(df):
        fig_ablation(df, fdir, cn)
        fig_naive(nv, fdir)
        fig_baselines(df, fdir)
        fig_confusion(fdir, "mlp_d")
        fig_confusion(fdir, "lgbm")
        fig_training_curves(fdir)
    from .report89 import stage8_tables, stage9_tables
    stage8_tables(tdir, fdir, made)
    stage9_tables(tdir, fdir, made)
    figs = sorted(p.stem for p in fdir.glob("*.png"))
    return {"tables": made, "figures": figs}

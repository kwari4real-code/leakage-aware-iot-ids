"""Paper tables and figures for Stage 8 (factorial ablation, feature selection) and Stage 9 (statistics,
transfer, efficiency). Built only from saved outputs; called by report.build_figures_tables()."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from .report import GRID, INK, INK2, MODEL_LABEL, PALETTE, SHORT, STRAT_LABEL, _fmt, _pm, _style
from .utils import load_json, save_csv, save_fig

EFFECT_LABEL = {"depth": "Depth (4 vs 2 layers)", "bn": "Batch normalisation", "dropout": "Dropout (0.3 vs 0)",
                "smote": "SMOTE"}


def _eff_label(e):
    return " × ".join(EFFECT_LABEL[p].split(" (")[0] for p in e.split(" x ")) if " x " in e else EFFECT_LABEL[e]


def _ci(r, d=4):
    return f"{r['estimate']:+.{d}f} [{r['ci_low']:+.{d}f}, {r['ci_high']:+.{d}f}]"


def stage8_tables(tdir, fdir, made):
    from .stage8 import factorial_effects, factorial_runs, feature_selection_runs
    fr = factorial_runs()
    if len(fr):
        rows = []
        for (ds, cfg), g in fr.groupby(["dataset", "config"]):
            r0 = g.iloc[0]
            rows.append({"Dataset": SHORT.get(ds, ds), "Depth": int(r0.depth), "BN": "yes" if r0.bn else "no",
                         "Dropout": 0.3 if r0.dropout else 0.0, "Imbalance": "SMOTE" if r0.smote else "none",
                         "Parameters": int(r0.n_params) if pd.notna(r0.n_params) else None,
                         "LR multiplier": f"{r0.lr_multiplier:.3g}",
                         "Macro-F1": _fmt(*_pm(g.macro_f1)), "F1, 3 rarest classes": _fmt(*_pm(g.rare3_f1)),
                         "Balanced accuracy": _fmt(*_pm(g.balanced_accuracy)), "splits": g.seed.nunique()})
        save_csv(pd.DataFrame(rows), tdir / "Table_factorial_configurations.csv")
        made["Table_factorial_configurations"] = len(rows)
        eff = pd.concat([factorial_effects(fr, r) for r in ("macro_f1", "rare3_f1", "balanced_accuracy")],
                        ignore_index=True)
        if len(eff):
            t = pd.DataFrame({"Dataset": eff.dataset.map(SHORT), "Response": eff.response,
                              "Effect": eff.effect.map(_eff_label), "Estimate [95% CI]": eff.apply(_ci, axis=1),
                              "p (Holm)": eff.p_holm.map(lambda p: f"{p:.3g}"),
                              "|effect| >= 0.01": eff.estimate.abs() >= 0.01, "splits": eff.splits})
            save_csv(t, tdir / "Table_factorial_effects.csv")
            made["Table_factorial_effects"] = len(t)
            fig_factorial(eff[eff.response == "macro_f1"], fdir)
    fs = feature_selection_runs()
    if len(fs) and fs.percent_kept.nunique() > 1:
        rows = []
        for (ds, k), g in fs.groupby(["dataset", "percent_kept"]):
            rows.append({"Dataset": SHORT.get(ds, ds), "Variables kept (%)": k,
                         "Input variables": int(g.n_input_variables.iloc[0]),
                         "Encoded features": f"{g.n_encoded_features.min()}-{g.n_encoded_features.max()}",
                         "Macro-F1": _fmt(*_pm(g.macro_f1)),
                         "Δ vs all variables": "-" if k == 100 else _fmt(*_pm(g.delta_vs_all.dropna())),
                         "splits": g.seed.nunique()})
        save_csv(pd.DataFrame(rows), tdir / "Table_feature_selection.csv")
        made["Table_feature_selection"] = len(rows)


def fig_factorial(eff, fdir):
    dsets = [d for d in C.RUN_ORDER if d in set(eff.dataset)]
    order = list(EFFECT_LABEL) + [e for e in eff.effect.unique() if " x " in e]
    fig, axes = plt.subplots(1, len(dsets), figsize=(3.2 * len(dsets), 4.0), squeeze=False, sharey=True)
    for ax, ds in zip(axes[0], dsets):
        g = eff[eff.dataset == ds].set_index("effect").reindex(order)
        y = np.arange(len(order))[::-1]
        sig = g.p_holm < 0.05
        ax.axvline(0, color=INK2, linewidth=0.8)
        for s, col in ((False, PALETTE[7]), (True, PALETTE[0])):
            m = (sig == s).to_numpy()
            ax.errorbar(g.estimate[m], y[m], xerr=[g.estimate[m] - g.ci_low[m], g.ci_high[m] - g.estimate[m]],
                        fmt="o", ms=4, color=col, ecolor=col, elinewidth=1.2, capsize=2)
        ax.set_yticks(y, [_eff_label(e) for e in order], fontsize=7)
        ax.set_title(SHORT[ds], fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Effect on macro-F1", fontsize=8, color=INK2)
        _style(ax, "x")
    fig.tight_layout()
    save_fig(fig, fdir / "Fig_factorial_effects", C.FIG_DPI)
    plt.close(fig)


def stage9_tables(tdir, fdir, made):
    rep = C.PROJECT_ROOT / "reports_stage9"
    p = rep / "T9_tests.csv"
    if p.exists():
        t = pd.read_csv(p)
        if len(t):
            lab = {**MODEL_LABEL, **STRAT_LABEL}
            out = pd.DataFrame({
                "Family": t.family, "Dataset": t.dataset.map(SHORT).fillna(t.dataset), "Group": t.group,
                "A": t.A.map(lambda x: lab.get(x, x)), "B": t.B.map(lambda x: lab.get(x, x)),
                "Δ macro-F1 (A − B) [95% CI]": [f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]"
                                               for m, lo, hi in zip(t.diff_mean, t.ci_low, t.ci_high)],
                "p (corrected t)": t.p.map(lambda v: f"{v:.3g}"), "p (Holm)": t.p_holm.map(lambda v: f"{v:.3g}"),
                "Significant (Holm)": t.significant_holm, "|Δ| >= 0.01": t.practically_relevant,
                "McNemar p<0.05 (splits)": t["mcnemar_splits_p_lt_0.05"], "splits": t.n_splits})
            save_csv(out, tdir / "Table_statistical_tests.csv")
            made["Table_statistical_tests"] = len(out)
    p = rep / "T9_bootstrap_ci.csv"
    if p.exists():
        b = pd.read_csv(p)
        b = b[b.seed == 0]
        if len(b):
            rows = []
            for _, r in b.iterrows():
                row = {"Dataset": SHORT.get(r.dataset, r.dataset), "Model": MODEL_LABEL.get(r.model, r.model),
                       "Imbalance": STRAT_LABEL.get(r.imbalance, r.imbalance),
                       "Macro-F1 [95% CI]": f"{r.macro_f1:.4f} [{r.macro_f1_ci_low:.4f}, {r.macro_f1_ci_high:.4f}]"}
                for i in (1, 2, 3):
                    if f"rare{i}_class" in r and pd.notna(r[f"rare{i}_class"]):
                        row[f"Rare class {i}"] = f"{r[f'rare{i}_class']} (n={int(r[f'rare{i}_support'])})"
                        row[f"F1 {i} [95% CI]"] = (f"{r[f'rare{i}_f1']:.3f} [{r[f'rare{i}_f1_ci_low']:.3f}, "
                                                   f"{r[f'rare{i}_f1_ci_high']:.3f}]")
                rows.append(row)
            save_csv(pd.DataFrame(rows), tdir / "Table_bootstrap_ci_split0.csv")
            made["Table_bootstrap_ci_split0"] = len(rows)
    from .transfer import transfer_table
    tr = transfer_table()
    if len(tr):
        rows = []
        for (s, t, m), g in tr.groupby(["source", "target", "model"]):
            rows.append({"Source (train)": SHORT[s], "Target (test)": SHORT[t], "Model": MODEL_LABEL[m],
                         "Detection rate": _fmt(*_pm(g.detection_rate), d=3), "FPR": _fmt(*_pm(g.FPR), d=3),
                         "F1 (attack)": _fmt(*_pm(g.f1_attack), d=3), "ROC-AUC": _fmt(*_pm(g.roc_auc), d=3),
                         "Target attack share": f"{g.attack_share.mean():.3f}", "splits": g.seed.nunique()})
        save_csv(pd.DataFrame(rows), tdir / "Table_transfer.csv")
        made["Table_transfer"] = len(rows)
        fig_transfer(tr, fdir)
    effs = [pd.read_csv(f) for f in sorted(rep.glob("efficiency_*.csv"))] if rep.exists() else []
    if effs:
        e = pd.concat(effs, ignore_index=True).drop_duplicates(["dataset", "model", "device", "threads"], keep="last")
        save_csv(e, tdir / "Table_efficiency.csv")
        made["Table_efficiency"] = len(e)
        fig_efficiency(e, fdir)
    tts = [pd.read_csv(f) for f in sorted(rep.glob("training_time_*.csv"))] if rep.exists() else []
    if tts:
        save_csv(pd.concat(tts, ignore_index=True), tdir / "Table_training_time.csv")
        made["Table_training_time"] = sum(len(x) for x in tts)


def fig_transfer(tr, fdir):
    sets = [d for d in C.RUN_ORDER if d in set(tr.source) | set(tr.target)]
    models = [m for m in ("lgbm", "mlp_d") if m in set(tr.model)]
    fig, axes = plt.subplots(len(models), 2, figsize=(7.2, 3.1 * len(models)), squeeze=False)
    for i, m in enumerate(models):
        for j, (col, lab) in enumerate([("roc_auc", "ROC-AUC"), ("balanced_accuracy", "Balanced accuracy")]):
            ax = axes[i][j]
            M = tr[tr.model == m].groupby(["source", "target"])[col].mean().unstack().reindex(index=sets, columns=sets)
            ax.imshow(M.to_numpy(float), cmap="Blues", vmin=0.5, vmax=1.0)
            for a in range(len(sets)):
                for b in range(len(sets)):
                    v = M.iloc[a, b]
                    if pd.notna(v):
                        ax.text(b, a, f"{v:.2f}", ha="center", va="center", fontsize=8,
                                color="white" if v > 0.8 else INK)
            ax.set_xticks(range(len(sets)), [SHORT[s] for s in sets], fontsize=7)
            ax.set_yticks(range(len(sets)), [SHORT[s] for s in sets], fontsize=7)
            ax.set_xlabel("Tested on", fontsize=8, color=INK2)
            ax.set_ylabel("Trained on", fontsize=8, color=INK2)
            ax.set_title(f"{MODEL_LABEL[m]}: {lab}", fontsize=9, color=INK, loc="left")
            for s in ax.spines.values():
                s.set_visible(False)
    fig.tight_layout()
    save_fig(fig, fdir / "Fig_transfer", C.FIG_DPI)
    plt.close(fig)


def fig_efficiency(e, fdir):
    from .report import _runs
    runs = _runs()
    if runs.empty:
        return
    perf = runs[(runs.tag == "") & (runs.variant == "main") & (runs.imbalance == "none") & (runs.subset == "full")
                & (runs.task == "label")].groupby(["dataset", "model"]).macro_f1.mean()
    x = e[(e.device == "cpu") & (e.threads == 1) & (e.model != "preprocessing")].copy()
    if x.empty:
        return
    x["macro_f1"] = [perf.get((d, m), np.nan) for d, m in zip(x.dataset, x.model)]
    dsets = [d for d in C.RUN_ORDER if d in set(x.dataset)]
    models = [m for m in MODEL_LABEL if m in set(x.model)]
    fig, axes = plt.subplots(1, len(dsets), figsize=(3.2 * len(dsets), 3.2), squeeze=False)
    for ax, ds in zip(axes[0], dsets):
        g = x[x.dataset == ds].set_index("model")
        for k, m in enumerate(models):
            if m in g.index:
                ax.scatter(g.loc[m, "latency_ms_median"], g.loc[m, "macro_f1"], s=28, color=PALETTE[k],
                           label=MODEL_LABEL[m], zorder=3)
        ax.set_xscale("log")
        ax.set_title(SHORT[ds], fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Single-flow latency, 1 CPU thread (ms)", fontsize=7, color=INK2)
        _style(ax, "both")
    axes[0][0].set_ylabel("Macro-F1", fontsize=8, color=INK2)
    axes[0][-1].legend(frameon=False, fontsize=6, loc="lower right")
    fig.tight_layout()
    save_fig(fig, fdir / "Fig_efficiency", C.FIG_DPI)
    plt.close(fig)

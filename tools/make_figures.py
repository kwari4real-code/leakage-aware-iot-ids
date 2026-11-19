"""Regenerate the manuscript figures (Figs 1-10, Supplementary Figs S1-S2) from the saved result tables.

Usage (from the repository root):
    python tools/make_figures.py            # reads results/, writes figures/
    python tools/make_figures.py --results /path/to/results --out /path/to/figures

Inputs:  results/tables/*.csv (written by ids_revision.report.build_figures_tables) and the per-model
         confusion-matrix and training-curve figures in results/figures_pipeline/.
Outputs: PNG (300 dpi) and PDF for every figure.
"""
import re, sys, os, argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

_ap = argparse.ArgumentParser()
_root = Path(__file__).resolve().parents[1]
_ap.add_argument("--results", default=str(_root / "results"))
_ap.add_argument("--out", default=str(_root / "figures"))
_args, _ = _ap.parse_known_args()
T = str(Path(_args.results) / "tables") + os.sep
F = str(Path(_args.results) / "figures_pipeline") + os.sep
OUT = str(Path(_args.out)) + os.sep
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 9, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 300})
C = {"LightGBM": "#1f5fa8", "MLP-D": "#d95f02", "grey": "#7f7f7f"}
MODELS8 = ["LR", "DT", "RF", "XGBoost", "LightGBM", "MLP-S", "MLP-S-wide", "MLP-D"]
MCOL = dict(zip(MODELS8, ["#8c8c8c", "#b6b6b6", "#2b7bba", "#1f5fa8", "#0b3d78", "#f4a582", "#d95f02", "#a63603"]))
DS = ["CICIoT2023", "BoT-IoT", "ToN-IoT", "UNSW-NB15"]
DSL = {"CICIoT2023": "CICIoT2023\n(34 classes)", "BoT-IoT": "NF-BoT-IoT-v3\n(5 classes)", "ToN-IoT": "NF-ToN-IoT-v3\n(10 classes)", "UNSW-NB15": "NF-UNSW-NB15-v3\n(10 classes)"}

def pm(s):
    m = re.match(r"\s*([-+]?\d*\.?\d+)\s*±\s*(\d*\.?\d+)", str(s))
    return (float(m.group(1)), float(m.group(2))) if m else (np.nan, np.nan)

def save(fig, name):
    fig.savefig(OUT + name + ".png", bbox_inches="tight", dpi=300)
    fig.savefig(OUT + name + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print("saved", name)

# ---------------- Fig 1 workflow ----------------
def fig1():
    fig, ax = plt.subplots(figsize=(7.2, 4.9))
    ax.set_xlim(0, 100); ax.set_ylim(3, 66); ax.axis("off")
    def box(x, y, w, h, text, fc="#eef3fa", ec="#1f5fa8", fs=6, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.25)
    def arrow(x0, y0, x1, y1, style="-|>"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=9, lw=0.8, color="#333333"))
    # Stage A: dataset preparation (once per dataset)
    ax.text(1, 64.5, "A. Dataset preparation (once per dataset)", fontsize=8, fontweight="bold", bbox=dict(fc="white", ec="none", pad=1.5), zorder=5)
    A = ["Raw files\nSHA-256 checksum,\nschema validation", "Exact deduplication\non (feature vector, label);\nambiguous flows flagged",
         "Class-capped\nworking set\n(≤200k / ≤50k per class)", "Five frozen stratified\nsplits 64 / 16 / 20\n(seeds 0–4)"]
    xs = [1, 26, 51, 76]
    for x, t in zip(xs, A):
        box(x, 54, 22, 9.5, t)
    for i in range(3):
        arrow(xs[i] + 22.3, 58.75, xs[i + 1] - 0.3, 58.75)
    # Stage B per split
    ax.text(1, 51.5, "B. Per split (training partition only is used to fit anything)", fontsize=8, fontweight="bold", bbox=dict(fc="white", ec="none", pad=1.5), zorder=5)
    B = ["Preprocessor fitted on\ntraining rows: log1p +\nstandardise, ports → top-50\n+ IANA range, flags → bits,\none-hot (min 100)",
         "Optional: MI feature\nselection; resampling\n(ROS, SMOTE, B-SMOTE,\nSMOTENC) on training\nrows only",
         "Model training with\nfrozen hyperparameters\n(Optuna on split 0);\nearly stopping on\nvalidation partition",
         "Test partition:\nmacro-F1, per-class metrics,\nbenign FPR, bootstrap CIs;\nfull / unambiguous /\nnovel test flows"]
    for x, t in zip(xs, B):
        box(x, 36.5, 22, 14, t, fc="#fff4e6", ec="#d95f02")
    for i in range(3):
        arrow(xs[i] + 22.3, 43.5, xs[i + 1] - 0.3, 43.5)
    arrow(87, 53.7, 87, 50.8)
    # Stage C experiments
    ax.text(1, 33.3, "C. Experiments, each run through stage B on every split", fontsize=8, fontweight="bold", bbox=dict(fc="white", ec="none", pad=1.5), zorder=5)
    Cc = ["8 classifiers\n(LR, DT, RF, XGBoost,\nLightGBM, 3 MLPs)", "7 imbalance strategies;\nsynthetic–test\noverlap check",
          "2×2×2×2 factorial ablation\nof the MLP (320 runs);\nMI feature selection",
          "Shortcut ablation (ports,\nTTL, artefacts); binary\ncross-dataset transfer"]
    for x, t in zip(xs, Cc):
        box(x, 21.5, 22, 10.5, t, fc="#eef7ee", ec="#2a7d2a")
    arrow(87, 36.2, 87, 32.4)
    # Stage D controls and audit
    D = ["Controls: label shuffle;\nnaive protocol (no dedup.),\ndecomposed by copy status",
         "Statistics: corrected\nresampled t-test, Holm, exact\nMcNemar, bootstrap CIs",
         "Efficiency on fixed CPU:\nsize, latency, throughput,\nmemory, training time",
         "Audit: every metric\nrecomputed from saved\npredictions (1,024 runs)"]
    ax.text(1, 18.2, "D. Controls, statistical analysis, efficiency and audit", fontsize=8, fontweight="bold", bbox=dict(fc="white", ec="none", pad=1.5), zorder=5)
    for x, t in zip(xs, D):
        box(x, 4, 22, 10.5, t, fc="#f3f0f8", ec="#6a4c93")
    arrow(87, 21.2, 87, 17.2)
    save(fig, "Fig1_workflow")

# ---------------- Fig 2 class distribution ----------------
def fig2():
    d = pd.read_csv(T + "Table_class_partitions.csv")
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 5.2), gridspec_kw={"width_ratios": [1.9, 1, 1, 1]})
    for ax, ds in zip(axes, DS):
        s = d[d.dataset == ds].sort_values("unique_rows", ascending=True)
        y = np.arange(len(s))
        ax.barh(y + 0.27, s.raw_rows, 0.27, color="#c7d4e8", label="Raw flows")
        ax.barh(y, s.unique_rows, 0.27, color="#1f5fa8", label="Unique flows (after deduplication)")
        ax.barh(y - 0.27, s.working_set_rows, 0.27, color="#d95f02", label="Working set")
        ax.set_yticks(y); ax.set_yticklabels([c.replace("_", "_​") for c in s["class"]], fontsize=5.5 if ds == "CICIoT2023" else 7)
        ax.set_xscale("log"); ax.set_xlim(1e2, 5e7); ax.set_xticks([1e2, 1e4, 1e6]); ax.tick_params(axis="x", labelsize=7)
        ax.set_title(DSL[ds]); ax.grid(axis="x", lw=0.3, alpha=0.5)
        ax.set_xlabel("Flows (log scale)")
        # mark three rarest
        for yy in y[:3]:
            ax.get_yticklabels()[yy].set_fontweight("bold")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(w_pad=0.6, rect=(0, 0.03, 1, 1))
    save(fig, "Fig2_class_distribution")

# ---------------- Fig 3 naive vs dedup ----------------
def fig3():
    a = pd.read_csv(T + "Table_naive_vs_dedup.csv")
    b = pd.read_csv(T + "Table_naive_decomposition.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1, 1.25]})
    # left: inflation
    y = np.arange(len(DS))
    for j, m in enumerate(["LightGBM", "MLP-D"]):
        vals, errs = [], []
        for ds in DS:
            r = a[(a.Dataset == ds) & (a.Model == m)].iloc[0]
            v, e = pm(r["Inflation (naive − deduplicated)"]); vals.append(v); errs.append(e)
        ax1.errorbar(vals, y + (0.15 if j == 0 else -0.15), xerr=errs, fmt="o", color=C[m], ms=5, capsize=2, lw=1, label=m)
    ax1.axvline(0, color="k", lw=0.6)
    ax1.set_yticks(y); ax1.set_yticklabels(DS); ax1.invert_yaxis()
    ax1.set_xlabel("Naive − deduplicated macro-F1 (mean ± SD, splits 0–2)")
    ax1.set_title("a  Effect of keeping duplicates"); ax1.legend(loc="upper right", fontsize=7)
    ax1.grid(axis="x", lw=0.3, alpha=0.5)
    # right: decomposition by group
    groups = ["same_label_copy", "other_label_copy", "novel"]
    gl = ["Copy in training,\nsame label", "Copy in training,\nother label", "Novel flow"]
    gc = ["#1f5fa8", "#c0392b", "#7f7f7f"]
    x = np.arange(len(DS)); w = 0.13
    for j, m in enumerate(["lgbm", "mlp_d"]):
        for k, g in enumerate(groups):
            vals, shares = [], []
            for ds in DS:
                r = b[(b.dataset == ds) & (b.model == m) & (b.group == g)].iloc[0]
                vals.append(r.macro_f1); shares.append(r.share_of_test)
            off = (j - 0.5) * 3.3 * w + (k - 1) * w
            ax2.bar(x + off, vals, w, color=gc[k], alpha=1 if j == 0 else 0.45, edgecolor="none",
                    label=gl[k] if j == 0 else None)
            if j == 0:
                for xi, v, s in zip(x + off, vals, shares):
                    ax2.text(xi, v + 0.01, f"{s*100:.0f}%", ha="center", fontsize=4.8, rotation=90, color="#333")
    ax2.set_xticks(x); ax2.set_xticklabels(DS); ax2.set_ylim(0, 1.08)
    ax2.set_ylabel("Macro-F1, naive protocol")
    ax2.set_title("b  Naive-protocol macro-F1 by test-flow group")
    h, l = ax2.get_legend_handles_labels()
    from matplotlib.patches import Patch
    h += [Patch(fc="#555", alpha=1), Patch(fc="#555", alpha=0.45)]; l += ["LightGBM", "MLP-D"]
    ax2.legend(h, l, fontsize=6, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    ax2.grid(axis="y", lw=0.3, alpha=0.5)
    fig.tight_layout()
    save(fig, "Fig3_naive_vs_dedup")

# ---------------- Fig 4 baselines ----------------
def fig4():
    d = pd.read_csv(T + "Table_baselines_full_test.csv")
    d = d[(d.Task == "label") & (d.Imbalance == "none")]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.6), sharey=True)
    for ax, ds in zip(axes, DS):
        s = d[d.Dataset == ds].set_index("Model").loc[MODELS8]
        v = np.array([pm(x)[0] for x in s.macro_f1]); e = np.array([pm(x)[1] for x in s.macro_f1])
        y = np.arange(len(MODELS8))
        ax.barh(y, v, xerr=e, color=[MCOL[m] for m in MODELS8], height=0.65, error_kw={"lw": 0.8, "capsize": 2})
        for yi, vi in zip(y, v):
            ax.text(vi + 0.004, yi, f"{vi:.3f}", va="center", fontsize=5.5, bbox=dict(fc="white", ec="none", pad=0.3))
        ax.set_yticks(y); ax.set_yticklabels(MODELS8)
        if ds == DS[0]: ax.invert_yaxis()
        lo = max(0, v.min() - 0.08); ax.set_xlim(lo, min(1.0, v.max() + 0.06))
        ax.set_title(DSL[ds]); ax.grid(axis="x", lw=0.3, alpha=0.5); ax.tick_params(axis="x", labelsize=7)
    fig.supxlabel("Test macro-F1 (mean ± SD over five splits)", fontsize=7.5, y=0.02)
    fig.tight_layout(w_pad=0.5, rect=(0, 0.04, 1, 1))
    save(fig, "Fig4_baselines")

# ---------------- Fig 5 confusion composite ----------------
def composite(name, pairs, size=(7.2, 7.0)):
    fig, axes = plt.subplots(2, 2, figsize=size)
    for ax, (fn, title) in zip(axes.ravel(), pairs):
        im = Image.open(F + fn)
        ax.imshow(im); ax.axis("off"); ax.set_title(title, fontsize=8, loc="left")
    fig.tight_layout(h_pad=0.2, w_pad=0.2)
    save(fig, name)

def fig5():
    composite("Fig5_confusion", [("Fig_confusion_CICIoT2023_lgbm.png", "a  CICIoT2023 – LightGBM"),
                                 ("Fig_confusion_CICIoT2023_mlp_d.png", "b  CICIoT2023 – MLP-D"),
                                 ("Fig_confusion_BoT-IoT_lgbm.png", "c  NF-BoT-IoT-v3 – LightGBM"),
                                 ("Fig_confusion_BoT-IoT_mlp_d.png", "d  NF-BoT-IoT-v3 – MLP-D")])
    composite("FigS1_confusion", [("Fig_confusion_ToN-IoT_lgbm.png", "a  NF-ToN-IoT-v3 – LightGBM"),
                                  ("Fig_confusion_ToN-IoT_mlp_d.png", "b  NF-ToN-IoT-v3 – MLP-D"),
                                  ("Fig_confusion_UNSW-NB15_lgbm.png", "c  NF-UNSW-NB15-v3 – LightGBM"),
                                  ("Fig_confusion_UNSW-NB15_mlp_d.png", "d  NF-UNSW-NB15-v3 – MLP-D")])

# ---------------- Fig 6 shortcut ablation ----------------
def fig6():
    d = pd.read_csv(T + "Table_shortcut_ablation.csv")
    VL = {"all_ports": "+ source port\n(all ports)", "no_dst": "− destination port", "no_ports": "− both ports", "no_ttl": "− TTL fields", "no_artefact": "− artefact fields"}
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [0.85, 1, 1, 1]})
    for ax, ds in zip(axes, DS):
        s = d[d.Dataset == ds]
        variants = [v for v in ["all_ports", "no_dst", "no_ports", "no_ttl", "no_artefact"] if v in set(s.Variant)]
        y = np.arange(len(variants))
        for j, m in enumerate(["LightGBM", "MLP-D"]):
            base = s[(s.Model == m) & (s.Variant == "main")].iloc[0]
            bf, bn = pm(base["macro-F1 full"])[0], pm(base["macro-F1 common novel"])[0]
            for k, (col, ref, mk) in enumerate([("macro-F1 full", bf, "o"), ("macro-F1 common novel", bn, "s")]):
                vals, errs = [], []
                for v in variants:
                    r = s[(s.Model == m) & (s.Variant == v)].iloc[0]
                    vals.append(pm(r[col])[0] - ref); errs.append(pm(r[col])[1])
                off = (j - 0.5) * 0.36 + (k - 0.5) * 0.16
                ax.errorbar(vals, y + off, xerr=errs, fmt=mk, color=C[m], ms=3.5, capsize=1.5, lw=0.8,
                            mfc=C[m] if k == 0 else "white", label=f"{m}, {'full test' if k == 0 else 'common novel'}")
        ax.axvline(0, color="k", lw=0.6)
        ax.set_yticks(y); ax.set_yticklabels([VL[v] for v in variants], fontsize=6.5); ax.set_ylim(3.6, -0.6)
        ax.set_title(DSL[ds]); ax.grid(axis="x", lw=0.3, alpha=0.5)
        ax.set_xlabel("Δ macro-F1 vs main features", fontsize=7)
        ax.axvspan(-0.01, 0.01, color="#eeeeee", zorder=0)
        if ds == "UNSW-NB15":
            ax.set_xlim(-0.045, 0.03); ax.set_xticks([-0.04, -0.02, 0, 0.02])
        else:
            ax.set_xlim(-0.016, 0.016); ax.set_xticks([-0.01, 0, 0.01])
        ax.tick_params(axis="x", labelsize=6.5)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.5, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(w_pad=0.4, rect=(0, 0.05, 1, 1))
    save(fig, "Fig6_shortcut_ablation")

# ---------------- Fig 7 imbalance ----------------
def fig7():
    d = pd.read_csv(T + "Table_imbalance_strategies.csv")
    S = ["Class-weighted", "Focal loss", "Random oversampling", "SMOTE", "Borderline-SMOTE", "SMOTENC"]
    fig, axes = plt.subplots(3, 4, figsize=(7.2, 6.0), sharey="row")
    rows = [("Δ macro-F1 vs none", "Δ macro-F1"), ("Δ rare recall vs none", "Δ recall,\n3 rarest classes"), (None, "Δ precision,\n3 rarest classes")]
    for ci, ds in enumerate(DS):
        s = d[d.Dataset == ds]
        for ri, (col, lab) in enumerate(rows):
            ax = axes[ri, ci]
            for j, m in enumerate(["LightGBM", "MLP-D"]):
                sm = s[s.Model == m]
                if col is None:
                    base = pm(sm[sm.Strategy == "No handling"].iloc[0]["Rare-class precision"])[0]
                vals, errs, ys = [], [], []
                for k, st in enumerate(S):
                    r = sm[sm.Strategy == st]
                    if len(r) == 0: continue
                    if col is None:
                        v, e = pm(r.iloc[0]["Rare-class precision"]); v -= base
                    else:
                        v, e = pm(r.iloc[0][col])
                    vals.append(v); errs.append(e); ys.append(k)
                ax.errorbar(vals, np.array(ys) + (0.17 if j == 0 else -0.17), xerr=errs, fmt="o", color=C[m], ms=3.5, capsize=1.5, lw=0.8, label=m)
            ax.axvline(0, color="k", lw=0.6)
            ax.set_yticks(range(len(S))); ax.set_yticklabels(S, fontsize=6.5)
            if ci == 0: ax.invert_yaxis()
            ax.grid(axis="x", lw=0.3, alpha=0.5)
            if ri == 0: ax.set_title(DSL[ds])
            if ci == 0: ax.set_ylabel(lab, fontsize=7)
            if ri == 2: ax.set_xlabel("Change vs no handling", fontsize=7)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(h_pad=0.6, w_pad=0.4, rect=(0, 0.03, 1, 1))
    save(fig, "Fig7_imbalance")

# ---------------- Fig 8 factorial ----------------
def fig8():
    d = pd.read_csv(T + "Table_factorial_effects.csv")
    d = d[d.Response == "macro_f1"]
    effs = list(dict.fromkeys(d[d.Dataset == "CICIoT2023"].Effect))
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 3.0), sharex=True, sharey=True)
    for ax, ds in zip(axes, DS):
        s = d[d.Dataset == ds].set_index("Effect").loc[effs]
        for i, (e, r) in enumerate(s.iterrows()):
            m = re.match(r"([-+]?\d*\.?\d+)\s*\[([-+]?\d*\.?\d+),\s*([-+]?\d*\.?\d+)\]", r["Estimate [95% CI]"])
            v, lo, hi = map(float, m.groups())
            sig = float(r["p (Holm)"]) < 0.05
            ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt="o", color=C["LightGBM"] if sig else C["grey"], ms=4, mfc=C["LightGBM"] if sig else "white", capsize=1.5, lw=0.8)
        ax.axvline(0, color="k", lw=0.6); ax.axvspan(-0.01, 0.01, color="#eeeeee", zorder=0)
        ax.set_yticks(range(len(effs))); ax.set_yticklabels(effs, fontsize=6.5)
        if ds == DS[0]: ax.invert_yaxis()
        ax.set_title(DSL[ds]); ax.grid(axis="x", lw=0.3, alpha=0.5)
        ax.set_xlabel("Effect on test macro-F1", fontsize=7)
    fig.tight_layout(w_pad=0.4)
    save(fig, "Fig8_factorial")

# ---------------- Fig 10 efficiency ----------------
def fig10():
    e = pd.read_csv(T + "Table_efficiency.csv")
    b = pd.read_csv(T + "Table_baselines_full_test.csv")
    b = b[(b.Task == "label") & (b.Imbalance == "none")]
    MAP = {"lr": "LR", "dt": "DT", "rf": "RF", "xgb": "XGBoost", "lgbm": "LightGBM", "mlp_s": "MLP-S", "mlp_s_wide": "MLP-S-wide", "mlp_d": "MLP-D"}
    DMAP = {"CICIoT2023": "CICIoT2023", "NF-BoT-IoT-v3": "BoT-IoT", "NF-ToN-IoT-v3": "ToN-IoT", "NF-UNSW-NB15-v3": "UNSW-NB15"}
    e = e[(e.threads == 1.0) & (e.model != "preprocessing")].copy(); e["ds"] = e.dataset.map(DMAP); e["Model"] = e.model.map(MAP)
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.7))
    for ax, ds in zip(axes, DS):
        s = e[e.ds == ds]
        for _, r in s.iterrows():
            mf = pm(b[(b.Dataset == ds) & (b.Model == r.Model)].iloc[0].macro_f1)[0]
            area = 10 + 60 * np.sqrt(r.size_MB / e.size_MB.max())
            ax.scatter(r.latency_ms_median, mf, s=area, color=MCOL[r.Model], edgecolor="k", lw=0.3, zorder=3, label=r.Model)
        ax.set_xscale("log"); ax.set_title(DSL[ds]); ax.grid(lw=0.3, alpha=0.5)
        ax.set_xlim(0.07, 60); ax.tick_params(labelsize=7)
        if ds == "CICIoT2023":
            ax.text(0.98, 0.04, "RF: not measured\n(memory limit)", transform=ax.transAxes, ha="right", fontsize=5.5, color="#555")
    axes[0].set_ylabel("Test macro-F1")
    h, l = axes[1].get_legend_handles_labels()
    order = [l.index(m) for m in MODELS8 if m in l]
    fig.legend([h[i] for i in order], [l[i] for i in order], fontsize=6.5, ncol=8, loc="lower center", bbox_to_anchor=(0.5, -0.03), handletextpad=0.3, columnspacing=1.0, markerscale=0.8)
    fig.supxlabel("Median latency per flow, one CPU thread (ms, log scale)", fontsize=7.5, y=0.05)
    fig.tight_layout(w_pad=0.5, rect=(0, 0.1, 1, 1))
    save(fig, "Fig10_efficiency")

if __name__ == "__main__":
    for f in [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig10]:
        f()
    import shutil
    shutil.copy(F + "Fig_transfer.png", OUT + "Fig9_transfer.png"); shutil.copy(F + "Fig_transfer.pdf", OUT + "Fig9_transfer.pdf")
    shutil.copy(F + "Fig_training_curves_mlp_d.png", OUT + "FigS2_training_curves.png")

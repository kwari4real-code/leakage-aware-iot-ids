"""Final audit: independent re-checks of everything the paper will report.

Each check reports PASS, WARN or FAIL with evidence. Nothing is modified except the report files.
  1  stage completion and failed runs
  2  frozen splits: checksums, disjoint partitions, full coverage
  3  class-count arithmetic (raw = invalid + duplicates + unique; partitions sum to the working set)
  4  run configuration matches the frozen data (partition sizes, class list)
  5  every reported metric recomputed from the saved per-row predictions
  6  saved y_true equals the working-set labels at the saved test indices
  7  label-shuffle sanity runs are at chance level
  8  summary tables agree with the per-run metric files
  9  environment and version records present
"""
import json
import zipfile

import numpy as np
import pandas as pd

from . import config as C
from .metrics import compute_metrics
from .splits import load_split
from .utils import Stages, df_markdown, labels_from_confusion, load_json, now


def _qa_sets():
    """Main datasets plus any naive-protocol control datasets that have been built."""
    extra = [n + "__naive" for n in C.RUN_ORDER
             if (C.PROJECT_ROOT / "datasets" / (n + "__naive") / "state" / "splits.done").exists()]
    return list(C.RUN_ORDER) + extra


def final_audit(tolerance=1e-9):
    checks = []
    sets = _qa_sets()

    def add(n, name, status, detail):
        checks.append({"#": n, "check": name, "status": status, "detail": detail})

    # 1 ---------------------------------------------------------------- completion
    inc, failed = [], []
    for name in C.RUN_ORDER:
        st = Stages(C.PROJECT_ROOT / "datasets" / name)
        for s in ("splits", "stage5_mi"):
            if not st.done(s):
                inc.append(f"{name}:{s}")
    res_root = C.PROJECT_ROOT / "results"
    run_dirs = sorted(p.parent for p in res_root.rglob("DONE")) if res_root.exists() else []
    failed = sorted(str(p.parent.relative_to(res_root)) for p in res_root.rglob("FAILED.txt")) if res_root.exists() else []
    qroot = C.PROJECT_ROOT / "results_quarantine"
    pending = []
    if qroot.exists():
        for q in qroot.rglob("QUARANTINE_REASON.txt"):
            rel = q.parent.relative_to(qroot)
            orig = res_root / rel.parent / rel.name.rsplit("_", 1)[0]
            if not (orig / "DONE").exists():
                pending.append(str(orig.relative_to(res_root)))
    add(1, "Stages 4-5 complete; no failed runs", "FAIL" if inc or failed or pending else "PASS",
        f"incomplete: {inc or 'none'}; failed runs: {failed or 'none'}; "
        f"quarantined, not yet retrained: {pending or 'none'}; completed runs: {len(run_dirs)}")

    # 2 ---------------------------------------------------------------- splits
    problems, cache = [], {}
    for name in sets:
        root = C.PROJECT_ROOT / "datasets" / name
        sch = load_json(root / "schema.json")
        cols = ["label"] + (["cat8"] if sch["kind"] == "ciciot" else [])
        feats = pd.read_parquet(root / "workset" / "features.parquet", columns=cols)
        n = len(feats)
        for seed in C.SPLIT_SEEDS:
            try:
                tr, va, te = load_split(root, seed)
            except Exception as e:
                problems.append(f"{name} s{seed}: {e}")
                continue
            allix = np.concatenate([tr, va, te])
            if len(allix) != n or len(np.unique(allix)) != n:
                problems.append(f"{name} s{seed}: partitions overlap or miss rows")
            cache[(name, seed)] = (len(tr), len(va), len(te), te)
        for c in cols:
            cache[(name, c)] = feats[c].astype(str).to_numpy()
    add(2, "Frozen splits: checksums, disjoint, complete", "FAIL" if problems else "PASS",
        "; ".join(problems) or f"{len(sets) * len(C.SPLIT_SEEDS)} splits verified ({len(sets)} datasets)")

    # 3 ---------------------------------------------------------------- arithmetic
    problems = []
    for name in C.RUN_ORDER:
        rep = C.PROJECT_ROOT / "datasets" / name / "reports"
        f = pd.read_csv(rep / "T_class_flow.csv")
        bad = f[f["raw_rows"] != f["removed_missing_inf"] + f["removed_exact_duplicates"] + f["unique_rows"]]
        if len(bad):
            problems.append(f"{name}: raw != invalid+duplicates+unique for {bad['class'].tolist()}")
        if (f["working_set_rows"] > f["unique_rows"]).any():
            problems.append(f"{name}: working set exceeds unique rows")
        sp = pd.read_csv(rep / "T_split_class_counts.csv").set_index("class")
        ws = f.set_index("class")["working_set_rows"]
        for seed in C.SPLIT_SEEDS:
            tot = sp[f"s{seed}_train"] + sp[f"s{seed}_val"] + sp[f"s{seed}_test"]
            diff = (tot - ws.reindex(tot.index)).abs().sum()
            if diff:
                problems.append(f"{name} s{seed}: partition counts differ from working set by {int(diff)}")
        ds = load_json(rep / "dedup_summary.json")
        if ds["n_working_set"] != int(ws.sum()):
            problems.append(f"{name}: working-set total mismatch")
    add(3, "Class-count arithmetic", "FAIL" if problems else "PASS", "; ".join(problems) or "all identities hold")

    # 4-6 ------------------------------------------------------------- runs
    cfg_prob, met_prob, lab_prob, worst, n_lost = [], [], [], 0.0, 0
    for d in run_dirs:
        cfg, met = load_json(d / "config.json"), load_json(d / "metrics.json")
        rel = str(d.relative_to(res_root))
        key = (cfg["dataset"], cfg["seed"])
        if key in cache:
            ntr, nva, nte, te = cache[key]
            if (cfg["n_train"], cfg["n_val"], cfg["n_test"]) != (ntr, nva, nte):
                cfg_prob.append(rel)
        classes = load_json(C.PROJECT_ROOT / "datasets" / cfg["dataset"] / "preproc" / f"classes_{cfg['task']}.json")
        if classes != cfg["classes"]:
            cfg_prob.append(rel + " (class list)")
        if not (d / "preds.npz").exists():
            if not (d / "PREDS_LOST.txt").exists():
                lab_prob.append(rel + " (preds.npz missing: run the Repair cell)")
                continue
            # predictions lost: verify metrics from the confusion matrix and its row sums against the split
            n_lost += 1
            y, yp = labels_from_confusion(d / "confusion.csv")
            lut = {c: i for i, c in enumerate(classes)}
            if key in cache:
                truth = np.array([lut[c] for c in cache[(cfg["dataset"], cfg["task"])][cache[key][3]]])
                if not np.array_equal(np.bincount(truth, minlength=len(classes)),
                                      np.bincount(y, minlength=len(classes))):
                    lab_prob.append(rel + " (confusion row sums)")
            recomputed = compute_metrics(y, yp, classes)[0]
            for k in ("macro_f1", "weighted_f1", "accuracy", "balanced_accuracy", "mcc"):
                diff = abs(recomputed[k] - met["full"][k])
                worst = max(worst, diff)
                if diff > tolerance:
                    met_prob.append(f"{rel}:{k}")
            continue
        z = np.load(d / "preds.npz")
        y, yp = z["y_true"].astype(int), z["y_pred"].astype(int)
        if key in cache and not np.array_equal(np.sort(z["idx_te"]), np.sort(cache[key][3])):
            lab_prob.append(rel + " (test indices)")
        lut = {c: i for i, c in enumerate(classes)}
        truth = np.array([lut[c] for c in cache[(cfg["dataset"], cfg["task"])][z["idx_te"]]])
        if not np.array_equal(truth, y):
            lab_prob.append(rel)
        recomputed = compute_metrics(y, yp, classes)[0]
        for k in ("macro_f1", "weighted_f1", "accuracy", "balanced_accuracy", "mcc"):
            diff = abs(recomputed[k] - met["full"][k])
            worst = max(worst, diff)
            if diff > tolerance:
                met_prob.append(f"{rel}:{k}")
    add(4, "Run configs match frozen data", "FAIL" if cfg_prob else "PASS",
        f"{len(cfg_prob)} mismatches {cfg_prob[:5]}" if cfg_prob else f"{len(run_dirs)} runs checked")
    add(5, "Metrics recomputed from saved predictions", "FAIL" if met_prob else "PASS",
        f"{len(met_prob)} mismatches {met_prob[:5]}" if met_prob else f"max |difference| = {worst:.2e}"
        + (f"; {n_lost} runs with lost predictions checked from their confusion matrices" if n_lost else ""))
    add(6, "Saved labels match working-set labels", "FAIL" if lab_prob else "PASS",
        f"{len(lab_prob)} mismatches {lab_prob[:5]}" if lab_prob else "all test labels and indices match")

    # 7 ---------------------------------------------------------------- label shuffle
    sh = [d for d in run_dirs if "shuffled" in d.parent.name]
    if not sh:
        add(7, "Label-shuffle runs at chance level", "WARN", "no label-shuffle runs yet")
    else:
        out, flag = [], False
        for d in sh:
            cfg, met = load_json(d / "config.json"), load_json(d / "metrics.json")
            K = len(cfg["classes"])
            f1 = met["full"]["macro_f1"]
            ok = f1 <= max(2.0 / K, 0.2)        # chance macro-F1 is about 1/K; flag anything clearly above it
            flag |= not ok
            out.append(f"{cfg['dataset']} {f1:.3f} (1/K={1 / K:.3f})")
        add(7, "Label-shuffle runs at chance level", "FAIL" if flag else "PASS", "; ".join(out))

    # 8 ---------------------------------------------------------------- tables vs runs
    p = res_root / "summary_runs.csv"
    if p.exists() and run_dirs:
        s = pd.read_csv(p)
        s = s[s.subset == "full"]
        n_mis = 0
        for d in run_dirs:
            cfg, met = load_json(d / "config.json"), load_json(d / "metrics.json")
            row = s[(s.dataset == cfg["dataset"]) & (s.task == cfg["task"]) & (s.variant == cfg["variant"])
                    & (s.model == cfg["model"]) & (s.imbalance == cfg["imbalance"]) & (s.seed == cfg["seed"])
                    & (s.tag.fillna("") == cfg["tag"])]
            if len(row) != 1 or abs(float(row["macro_f1"].iloc[0]) - met["full"]["macro_f1"]) > tolerance:
                n_mis += 1
        add(8, "Summary table agrees with run files", "FAIL" if n_mis else "PASS",
            f"{n_mis} mismatching rows" if n_mis else f"{len(run_dirs)} rows verified")
    else:
        add(8, "Summary table agrees with run files", "WARN", "no runs summarised yet")

    # 9 ---------------------------------------------------------------- provenance
    prov = sorted(p.name for p in (C.PROJECT_ROOT / "provenance").glob("*.json"))
    need = {"raw_checksums.json", "env_stage4.json"}
    add(9, "Provenance records present", "PASS" if need <= set(prov) else "WARN", ", ".join(prov) or "none")

    tab = pd.DataFrame(checks)
    overall = "FAIL" if (tab.status == "FAIL").any() else ("WARN" if (tab.status == "WARN").any() else "PASS")
    md = "\n".join([f"# Final audit – {overall}", "", f"Generated {now()} UTC", "", df_markdown(tab), ""])
    out = C.PROJECT_ROOT / "paper"
    out.mkdir(parents=True, exist_ok=True)
    (out / "AUDIT_REPORT.md").write_text(md, encoding="utf-8")
    tab.to_csv(out / "audit_checks.csv", index=False)
    return overall, tab


def write_paper_bundle():
    """Zip of all tables, figures, the audit report and summary results, for upload / supplementary material."""
    z = C.PROJECT_ROOT / "paper_bundle.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in (C.PROJECT_ROOT / "paper").rglob("*"):
            if f.is_file():
                zf.write(f, f"paper/{f.relative_to(C.PROJECT_ROOT / 'paper').as_posix()}")
        p = C.PROJECT_ROOT / "results" / "summary_runs.csv"
        if p.exists():
            zf.write(p, "results/summary_runs.csv")
        for sub in ("reports_stage8", "reports_stage9"):
            for f in (C.PROJECT_ROOT / sub).rglob("*"):
                if f.is_file():
                    zf.write(f, f"{sub}/{f.relative_to(C.PROJECT_ROOT / sub).as_posix()}")
        for f in (C.PROJECT_ROOT / "provenance").glob("*.json"):
            zf.write(f, f"provenance/{f.name}")
    return z

"""Evaluation metrics (Stage 6+). Every averaging scheme is named explicitly.

Overall: accuracy, balanced accuracy, macro/weighted precision-recall-F1, MCC, Cohen's kappa.
Per class: support, TP, FP, FN, precision, recall, F1.
Intrusion-detection view (attack vs benign, positive class = attack, i.e. any non-benign label):
  FPR = benign flows predicted as any attack / benign flows
  FNR = attack flows predicted as benign / attack flows ; detection rate = 1 - FNR
Probability-based (when probabilities are available): one-vs-rest ROC-AUC and PR-AUC (average precision)
per class, with macro averages over classes present in the evaluated subset.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             cohen_kappa_score, confusion_matrix, matthews_corrcoef,
                             precision_recall_fscore_support, roc_auc_score)


def benign_index(classes):
    hits = [i for i, c in enumerate(classes) if c.lower().startswith("benign")]
    return hits[0] if hits else None


def per_class_table(y, yp, classes):
    K = len(classes)
    cm = confusion_matrix(y, yp, labels=np.arange(K))
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    sup = cm.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        r = np.where(sup > 0, tp / sup, np.nan)
        f = np.where(p + r > 0, 2 * p * r / (p + r), 0.0)
    return pd.DataFrame({"class": classes, "support": sup, "TP": tp, "FP": fp, "FN": fn,
                         "precision": p, "recall": r, "f1": np.where(sup > 0, f, np.nan)}), cm


def compute_metrics(y, yp, classes, proba=None):
    """Metrics over the classes present in `y` for macro averages (absent classes would be undefined)."""
    K = len(classes)
    present = np.unique(y)
    out = {"n": int(len(y)), "n_classes_present": int(len(present))}
    if len(y) == 0:
        return out, None, None
    out["accuracy"] = accuracy_score(y, yp)
    out["balanced_accuracy"] = balanced_accuracy_score(y, yp)
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y, yp, labels=present, average=avg, zero_division=0)
        out[f"{avg}_precision"], out[f"{avg}_recall"], out[f"{avg}_f1"] = p, r, f
    out["mcc"] = matthews_corrcoef(y, yp)
    out["cohen_kappa"] = cohen_kappa_score(y, yp)
    b = benign_index(classes)
    if b is not None:
        ben, att = y == b, y != b
        out["binary_FPR"] = float(np.mean(yp[ben] != b)) if ben.any() else np.nan
        out["binary_FNR"] = float(np.mean(yp[att] == b)) if att.any() else np.nan
        out["binary_detection_rate"] = 1 - out["binary_FNR"] if att.any() else np.nan
    tab, cm = per_class_table(y, yp, classes)
    if proba is not None:
        proba = np.asarray(proba, dtype=np.float64)
        aucs, aps = np.full(K, np.nan), np.full(K, np.nan)
        for k in present:
            t = (y == k).astype(int)
            if 0 < t.sum() < len(t):
                aucs[k] = roc_auc_score(t, proba[:, k])
                aps[k] = average_precision_score(t, proba[:, k])
        tab["roc_auc_ovr"], tab["pr_auc_ovr"] = aucs, aps
        out["macro_roc_auc_ovr"] = float(np.nanmean(aucs[present]))
        out["macro_pr_auc_ovr"] = float(np.nanmean(aps[present]))
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in out.items()}, tab, cm


def evaluate_subsets(y, yp, classes, proba=None, masks=None):
    """Evaluate on the full test set and on named boolean subsets (e.g. unambiguous, novel)."""
    res, tabs = {}, {}
    cm_full = None
    for name, m in [("full", None)] + list((masks or {}).items()):
        sel = np.ones(len(y), bool) if m is None else m
        o, t, cm = compute_metrics(y[sel], yp[sel], classes, None if proba is None else proba[sel])
        res[name] = o
        if t is not None:
            tabs[name] = t
        if name == "full":
            cm_full = cm
    return res, tabs, cm_full

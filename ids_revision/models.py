"""Model zoo for Stage 6+: classical baselines, gradient boosting and the MLP family (PyTorch).

All models receive the same preprocessed matrices. Class weighting uses one formula everywhere:
w_k = n / (K * n_k) computed on the training labels (sklearn's 'balanced').
MLP layer order (fixed, stated once in the paper): Linear -> BatchNorm (if used) -> ReLU -> Dropout (if used).
"""
import math
import time

import numpy as np

from .metrics import compute_metrics

MODELS = ["lr", "dt", "rf", "xgb", "lgbm", "mlp_s", "mlp_s_wide", "mlp_d"]
MLP_ARCH = {
    "mlp_s": {"hidden": (128, 64), "bn": False},          # original 'Improved NN V2' shape
    "mlp_d": {"hidden": (512, 256, 128, 64), "bn": True},  # original 'Improved NN V3' shape
    "mlp_s_wide": {"hidden": None, "bn": False},           # 2 layers, parameter count matched to mlp_d
}


def class_weights(y, K):
    n_k = np.bincount(y, minlength=K).astype(np.float64)
    w = np.where(n_k > 0, len(y) / (K * np.maximum(n_k, 1)), 0.0)
    return w


_XGB_DEVICE = None


def xgb_device():
    """'cuda' only if this XGBoost build can actually train on the GPU (tested once with a tiny fit)."""
    global _XGB_DEVICE
    if _XGB_DEVICE is None:
        _XGB_DEVICE = "cpu"
        if get_device() == "cuda":
            try:
                import xgboost as xgb
                xgb.XGBClassifier(n_estimators=2, device="cuda", tree_method="hist").fit(
                    np.random.rand(64, 4), np.arange(64) % 2)
                _XGB_DEVICE = "cuda"
            except Exception:
                pass
    return _XGB_DEVICE


def get_device():
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


# ---------------------------------------------------------------------------- classical / boosting
def _fit_sklearn(model, params, Xtr, ytr, imb, seed):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    cw = "balanced" if imb == "weighted" else None
    if model == "lr":
        m = LogisticRegression(C=params["C"], max_iter=params.get("max_iter", 300), class_weight=cw,
                               random_state=seed)
    elif model == "dt":
        m = DecisionTreeClassifier(max_depth=params["max_depth"], min_samples_leaf=params["min_samples_leaf"],
                                   criterion=params["criterion"], class_weight=cw, random_state=seed)
    elif model == "rf":
        m = RandomForestClassifier(n_estimators=params["n_estimators"], max_depth=params["max_depth"],
                                   min_samples_leaf=params["min_samples_leaf"], max_features=params["max_features"],
                                   class_weight=cw, n_jobs=-1, random_state=seed)
    else:
        raise ValueError(model)
    m.fit(Xtr, ytr)
    return m, {}


def _fit_xgb(params, Xtr, ytr, Xva, yva, K, imb, seed, device):
    import xgboost as xgb
    sw = class_weights(ytr, K)[ytr] if imb == "weighted" else None
    swv = class_weights(ytr, K)[yva] if imb == "weighted" else None
    m = xgb.XGBClassifier(objective="multi:softprob", num_class=K, n_estimators=params.get("n_estimators", 2000),
                          learning_rate=params["learning_rate"], max_depth=params["max_depth"],
                          subsample=params["subsample"], colsample_bytree=params["colsample_bytree"],
                          min_child_weight=params["min_child_weight"], reg_lambda=params["reg_lambda"],
                          tree_method="hist", device=device, early_stopping_rounds=50, eval_metric="mlogloss",
                          random_state=seed, n_jobs=-1)
    m.fit(Xtr, ytr, sample_weight=sw, eval_set=[(Xva, yva)],
          sample_weight_eval_set=[swv] if swv is not None else None, verbose=False)
    return m, {"best_iteration": int(m.best_iteration)}


def _fit_lgbm(params, Xtr, ytr, Xva, yva, K, imb, seed):
    import lightgbm as lgb
    sw = class_weights(ytr, K)[ytr] if imb == "weighted" else None
    swv = class_weights(ytr, K)[yva] if imb == "weighted" else None
    m = lgb.LGBMClassifier(objective="multiclass", num_class=K, n_estimators=params.get("n_estimators", 2000),
                           learning_rate=params["learning_rate"], num_leaves=params["num_leaves"],
                           min_child_samples=params["min_child_samples"], colsample_bytree=params["colsample_bytree"],
                           subsample=params["subsample"], subsample_freq=1, reg_lambda=params["reg_lambda"],
                           random_state=seed, n_jobs=-1, verbose=-1)
    import warnings
    with warnings.catch_warnings():          # newer LightGBM renames eval_set; behaviour is identical
        warnings.filterwarnings("ignore", message=".*eval_set.*")
        warnings.filterwarnings("ignore", category=UserWarning)
        m.fit(Xtr, ytr, sample_weight=sw, eval_set=[(Xva, yva)],
              eval_sample_weight=[swv] if swv is not None else None,
              callbacks=[lgb.early_stopping(50, verbose=False)])
    return m, {"best_iteration": int(m.best_iteration_ or params.get("n_estimators", 2000))}


# ---------------------------------------------------------------------------- MLP family
def mlp_hidden(model, d_in, K):
    if model != "mlp_s_wide":
        return MLP_ARCH[model]["hidden"]
    target = mlp_param_count(MLP_ARCH["mlp_d"]["hidden"], d_in, K, bn=True)
    # two equal-width layers: d*h + h + h*h + h + h*K + K = target  ->  h^2 + (d + K + 2) h + K - target = 0
    b = d_in + K + 2
    h = (-b + math.sqrt(b * b - 4 * (K - target))) / 2
    h = int(round(h / 8) * 8)
    return (h, h)


def mlp_param_count(hidden, d_in, K, bn):
    n, d = 0, d_in
    for h in hidden:
        n += d * h + h + (2 * h if bn else 0)
        d = h
    return n + d * K + K


def _build_mlp(model, d_in, K, dropout):
    import torch.nn as nn
    hidden = mlp_hidden(model, d_in, K)
    bn = MLP_ARCH[model]["bn"]
    layers, d = [], d_in
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if bn:
            layers.append(nn.BatchNorm1d(h))
        layers.append(nn.ReLU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        d = h
    layers.append(nn.Linear(d, K))
    return nn.Sequential(*layers), hidden


def build_custom_mlp(hidden, bn, dropout, d_in, K):
    """Used by the factorial ablation (Stage 8): any depth/width/BN/dropout combination."""
    import torch.nn as nn
    layers, d = [], d_in
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if bn:
            layers.append(nn.BatchNorm1d(h))
        layers.append(nn.ReLU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        d = h
    layers.append(nn.Linear(d, K))
    return nn.Sequential(*layers)


def parse_f8(model):
    """'f8_d4_bn1_do0' -> (4, 1, 0)."""
    _, d, b, o = model.split("_")
    return int(d[1:]), int(b[2:]), int(o[2:])


def f8_hidden(depth, d_in, K):
    """Depth 4 = MLP-D widths; depth 2 = two equal layers with the parameter count of MLP-D (MLP-S-wide shape)."""
    return MLP_ARCH["mlp_d"]["hidden"] if depth == 4 else mlp_hidden("mlp_s_wide", d_in, K)


def set_torch_seed(seed):
    import random

    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def train_mlp(net, Xtr, ytr, Xva, yva, K, params, imb, seed, device, max_epochs=50, patience=5,
              batch_size=1024, trial=None, loss_fn=None):
    """AdamW, mini-batches, early stopping on validation macro-F1 (best checkpoint restored).
    `loss_fn(logits, y)` may be supplied (e.g. focal loss in Stage 7); default cross-entropy (weighted if imb)."""
    import torch
    import torch.nn.functional as F
    set_torch_seed(seed)
    net = net.to(device)
    w = torch.tensor(class_weights(ytr, K), dtype=torch.float32, device=device) if imb == "weighted" else None
    if loss_fn is None:
        def loss_fn(logits, yb):
            return F.cross_entropy(logits, yb, weight=w)
    opt = torch.optim.AdamW(net.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    bytes_needed = Xtr.nbytes + Xva.nbytes
    on_dev = device == "cuda" and bytes_needed < 0.5 * torch.cuda.mem_get_info()[0] if device == "cuda" else True
    Xt = torch.from_numpy(Xtr)
    yt = torch.from_numpy(ytr.astype(np.int64))
    if on_dev:
        Xt, yt = Xt.to(device), yt.to(device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, bad, hist = -1.0, None, 0, []
    n = len(ytr)
    for ep in range(max_epochs):
        t0 = time.time()
        net.train()
        perm = torch.randperm(n, generator=g)
        tot = 0.0
        for i in range(0, n, batch_size):
            ix = perm[i:i + batch_size]
            if len(ix) < 2:          # BatchNorm cannot use a batch of one
                continue
            xb = Xt[ix.to(Xt.device)] if on_dev else Xt[ix].to(device, non_blocking=True)
            yb = yt[ix.to(yt.device)] if on_dev else yt[ix].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net(xb), yb)
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(ix)
        pva = predict_mlp(net, Xva, device).argmax(1)
        f1 = compute_metrics(yva, pva, [str(k) for k in range(K)])[0]["macro_f1"]
        hist.append({"epoch": ep + 1, "train_loss": tot / n, "val_macro_f1": f1, "seconds": time.time() - t0})
        if f1 > best + 1e-6:
            best, bad = f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
        if trial is not None:
            trial.report(f1, ep)
            if trial.should_prune():
                import optuna
                raise optuna.TrialPruned()
        if bad >= patience:
            break
    net.load_state_dict(best_state)
    return net, {"history": hist, "best_val_macro_f1": best, "epochs_run": len(hist),
                 "best_epoch": int(np.argmax([h["val_macro_f1"] for h in hist]) + 1)}


def predict_mlp(net, X, device, batch=65536):
    import torch
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(torch.softmax(net(torch.from_numpy(X[i:i + batch]).to(device)), 1).float().cpu().numpy())
    return np.concatenate(out)


# ---------------------------------------------------------------------------- unified entry point
def fit_model(model, params, d, imb="none", seed=0, device="cpu", trial=None, Xtr=None, ytr=None):
    """Train `model` on (Xtr, ytr) (defaults: d['Xtr'], d['ytr']) with validation d['Xva'], d['yva'].
    Returns (predict_proba function, info dict)."""
    Xtr = d["Xtr"] if Xtr is None else Xtr
    ytr = d["ytr"] if ytr is None else ytr
    K = len(d["classes"])
    t0 = time.time()
    if imb == "focal" and model not in MLP_ARCH:
        raise ValueError("Focal loss is defined for the neural networks only.")
    if model in ("lr", "dt", "rf"):
        m, info = _fit_sklearn(model, params, Xtr, ytr, imb, seed)
        proba = _sk_proba(m, K)
    elif model == "xgb":
        m, info = _fit_xgb(params, Xtr, ytr, d["Xva"], d["yva"], K, imb, seed, xgb_device() if device == "cuda" else "cpu")
        info["xgb_device"] = xgb_device() if device == "cuda" else "cpu"
        proba = _sk_proba(m, K)
    elif model == "lgbm":
        m, info = _fit_lgbm(params, Xtr, ytr, d["Xva"], d["yva"], K, imb, seed)
        proba = _sk_proba(m, K)
    elif model.startswith("f8_"):                       # Stage 8 factorial configuration
        depth, bn, do = parse_f8(model)
        hidden = f8_hidden(depth, Xtr.shape[1], K)
        set_torch_seed(seed)                              # weight initialisation seeded per split
        net = build_custom_mlp(hidden, bool(bn), params["dropout"] if do else 0.0, Xtr.shape[1], K)
        net, info = train_mlp(net, Xtr, ytr, d["Xva"], d["yva"], K, params, "none", seed, device, trial=trial)
        info["hidden"] = list(hidden)
        info["n_params"] = int(sum(p.numel() for p in net.parameters()))
        m = net

        def proba(X, _net=net):
            return predict_mlp(_net, X, device)
    elif model in MLP_ARCH:
        net, hidden = _build_mlp(model, Xtr.shape[1], K, params.get("dropout", 0.0))
        loss_fn = None
        if imb == "focal":
            from .imbalance import focal_loss_fn
            loss_fn = focal_loss_fn(2.0)
        net, info = train_mlp(net, Xtr, ytr, d["Xva"], d["yva"], K, params, "weighted" if imb == "weighted" else "none",
                              seed, device, trial=trial, loss_fn=loss_fn)
        info["hidden"] = list(hidden)
        info["n_params"] = int(sum(p.numel() for p in net.parameters()))
        m = net

        def proba(X, _net=net):
            return predict_mlp(_net, X, device)
    else:
        raise ValueError(model)
    info["train_seconds"] = time.time() - t0
    info["model_object"] = m
    return proba, info


def _sk_proba(m, K):
    def proba(X):
        p = m.predict_proba(X)
        if p.shape[1] != K:            # a class absent from training (cannot happen with stratified splits)
            full = np.zeros((len(X), K))
            full[:, m.classes_] = p
            return full
        return p
    return proba

"""Stage 7: imbalance-handling strategies (approved 2026-11-07).

Strategies
  none        - plain training (Stage 6 runs are reused)
  weighted    - class-weighted loss, w_k = n / (K n_k)
  focal       - focal loss, gamma = 2 (MLP-D only)
  ros         - random oversampling
  smote       - SMOTE, k = 5
  bsmote      - Borderline-SMOTE (borderline-1), k = 5
  smotenc     - SMOTENC, k = 5, on the categorical variables at model granularity (protocol level, port level +
                IANA range, TCP flag byte); synthetic values map to observed encodings (valid by construction)
Fixed rules
  - resampling acts ONLY on the already-preprocessed training rows of one split; validation and test rows are
    never resampled and preprocessing is not refitted;
  - target: every class below FLOOR_FRAC x (largest training class) is raised to that floor; larger classes are
    unchanged; k = min(5, n_k - 1);
  - hyperparameters are the Stage 6 values (tuned without imbalance handling), so only the strategy varies.
"""
import numpy as np

FLOOR_FRAC = 0.20
K_NEIGHBORS = 5
RESAMPLERS = ("ros", "smote", "bsmote", "smotenc")
STRATEGIES = {"lgbm": ["none", "weighted", "ros", "smote", "bsmote", "smotenc"],
              "mlp_d": ["none", "weighted", "focal", "ros", "smote", "bsmote", "smotenc"]}


def targets(y):
    counts = np.bincount(y)
    floor = int(FLOOR_FRAC * counts.max())
    return {int(k): floor for k, n in enumerate(counts) if 0 < n < floor}, floor


def categorical_columns(pp):
    cols = []
    for start, stop in pp.categorical_index_groups().values():
        cols.extend(range(start, stop))
    return np.array(sorted(cols), dtype=int)


def resample(d, strategy, seed):
    """Return (X_resampled, y_resampled, info). Synthetic rows are appended after the real rows."""
    from imblearn.over_sampling import SMOTE, SMOTENC, BorderlineSMOTE, RandomOverSampler
    X, y = d["Xtr"], d["ytr"]
    tgt, floor = targets(y)
    info = {"strategy": strategy, "floor": floor, "k_neighbors": K_NEIGHBORS, "seed": seed,
            "classes_raised": {d["classes"][k]: int(np.sum(y == k)) for k in tgt},
            "n_train_before": int(len(y))}
    if not tgt:
        info.update(n_synthetic=0, n_train_after=int(len(y)))
        return X, y, info
    k = int(min(K_NEIGHBORS, min(np.sum(y == c) for c in tgt) - 1))
    info["k_neighbors_used"] = k
    if strategy == "ros":
        s = RandomOverSampler(sampling_strategy=tgt, random_state=seed)
    elif strategy == "smote":
        s = SMOTE(sampling_strategy=tgt, k_neighbors=k, random_state=seed)
    elif strategy == "bsmote":
        s = BorderlineSMOTE(sampling_strategy=tgt, k_neighbors=k, m_neighbors=max(k * 2, 10), kind="borderline-1",
                            random_state=seed)
    elif strategy == "smotenc":
        return _smotenc_original_categories(d, tgt, k, seed, info)
    else:
        raise ValueError(strategy)
    Xr, yr = s.fit_resample(X, y)
    return _finish(d, X, y, np.ascontiguousarray(Xr, dtype=np.float32), np.asarray(yr, dtype=np.int64), info)


def _smotenc_original_categories(d, tgt, k, seed, info):
    """SMOTENC with the categorical variables (protocol codes, port, TCP flag byte) given at the granularity the
    model sees: each categorical block of the fitted preprocessor is coded by its distinct encoded patterns
    (one-hot level, port level + IANA range, flag byte). The transformed numeric features are the continuous part.
    Synthetic categorical codes are mapped back to an observed encoded pattern, so every synthetic flow has a valid
    encoding by construction.

    Why not raw port numbers (v0.10.1): imblearn's SMOTENC densifies the one-hot encoding of every categorical
    value, (n_new x k x n_levels) floats; with thousands of distinct raw ports this exhausts RAM. Raw ports outside
    the fitted top-port list are encoded as 'other' by the model anyway.
    Classes are resampled one at a time to bound memory."""
    from imblearn.over_sampling import SMOTE, SMOTENC
    pp, X, y = d["pp"], d["Xtr"], d["ytr"]
    blocks = [(c, g["start"], g["stop"]) for c, g in pp.groups.items() if g["type"] != "numeric"]
    num_idx = np.array([g["start"] for g in pp.groups.values() if g["type"] == "numeric"], dtype=int)
    if not blocks:
        Xr, yr = SMOTE(sampling_strategy=tgt, k_neighbors=k, random_state=seed).fit_resample(X, y)
        info["note"] = "no categorical columns: SMOTENC reduces to SMOTE"
        return _finish(d, X, y, np.ascontiguousarray(Xr, dtype=np.float32), np.asarray(yr, np.int64), info)
    patterns, codes = [], []
    for c, a, b in blocks:
        uniq, inv = np.unique(X[:, a:b], axis=0, return_inverse=True)
        patterns.append(uniq)
        codes.append(inv.reshape(-1).astype(np.float64))
    M = np.column_stack([X[:, num_idx].astype(np.float64)] + codes)
    cat_pos = list(range(len(num_idx), M.shape[1]))
    syn_parts, ysyn = [], []
    for j, (cls, n_target) in enumerate(sorted(tgt.items())):
        kc = int(min(k, np.sum(y == cls) - 1))
        Mr, yr = SMOTENC(categorical_features=cat_pos, sampling_strategy={cls: n_target}, k_neighbors=kc,
                         random_state=seed + j).fit_resample(M, y)
        syn_parts.append(Mr[len(y):])
        ysyn.append(np.asarray(yr[len(y):], np.int64))
        del Mr, yr
    syn = np.vstack(syn_parts)
    Xs = np.zeros((len(syn), X.shape[1]), np.float32)
    Xs[:, num_idx] = syn[:, :len(num_idx)].astype(np.float32)
    for i, (c, a, b) in enumerate(blocks):
        Xs[:, a:b] = patterns[i][syn[:, len(num_idx) + i].astype(np.int64)]
    info.update(n_categorical_variables=len(blocks), categorical_variables=[c for c, _, _ in blocks],
                categorical_levels={c: int(len(p)) for (c, _, _), p in zip(blocks, patterns)},
                smotenc_granularity="encoded categorical patterns; one class at a time")
    return _finish(d, X, y, np.vstack([X, Xs]).astype(np.float32), np.concatenate([y] + ysyn), info)


def _finish(d, X, y, Xr, yr, info):
    if not np.array_equal(Xr[:len(y)], X) or not np.array_equal(yr[:len(y)], y):
        raise RuntimeError("Resampler did not keep the real training rows first and unchanged.")
    syn = slice(len(y), len(yr))
    info.update(n_synthetic=int(len(yr) - len(y)), n_train_after=int(len(yr)),
                counts_after={d["classes"][c]: int(np.sum(yr == c)) for c in np.unique(yr[syn])},
                synthetic_validity=synthetic_validity(Xr[syn], d["pp"]))
    return Xr, yr, info


def synthetic_validity(Xs, pp):
    """Share of synthetic rows whose categorical blocks are not valid encodings
    (one-hot block must hold exactly one 1, flag bits must be 0/1, port block exactly one level + one range)."""
    if len(Xs) == 0:
        return {}
    bad_any = np.zeros(len(Xs), bool)
    out = {}
    for c, g in pp.groups.items():
        if g["type"] == "numeric":
            continue
        B = Xs[:, g["start"]:g["stop"]]
        not_binary = ~np.all((B == 0) | (B == 1), axis=1)
        if g["type"] == "onehot":
            bad = not_binary | (B.sum(1) != 1)
        elif g["type"] == "port":
            bad = not_binary | (B.sum(1) != 2)
        else:   # flags
            bad = not_binary
        bad_any |= bad
        out[c] = round(float(bad.mean()), 4)
    out["any_block_invalid"] = round(float(bad_any.mean()), 4)
    return out


def focal_loss_fn(gamma=2.0):
    import torch.nn.functional as F

    def loss(logits, y):
        logp = F.log_softmax(logits, 1).gather(1, y[:, None]).squeeze(1)
        return (-(1 - logp.exp()) ** gamma * logp).mean()
    return loss


def overlap_diagnostics(d, Xr, yr, n_rare=3):
    """For the rarest classes: is each rare test flow's nearest same-class training example synthetic, and how far
    are the nearest real vs nearest synthetic examples? Distances in the standardised feature space."""
    from sklearn.neighbors import NearestNeighbors
    n_real = len(d["ytr"])
    counts = np.bincount(d["ytr"], minlength=len(d["classes"]))
    rare = [int(k) for k in np.argsort(np.where(counts > 0, counts, np.inf))[:n_rare]]
    res = {}
    for k in rare:
        q = d["Xte"][d["yte"] == k]
        real = d["Xtr"][d["ytr"] == k]
        syn_idx = np.flatnonzero((yr == k) & (np.arange(len(yr)) >= n_real))
        if len(q) == 0 or len(syn_idx) == 0:
            res[d["classes"][k]] = {"n_test": int(len(q)), "n_synthetic": int(len(syn_idx))}
            continue
        syn = Xr[syn_idx]
        dr = NearestNeighbors(n_neighbors=1).fit(real).kneighbors(q)[0][:, 0]
        ds = NearestNeighbors(n_neighbors=1).fit(syn).kneighbors(q)[0][:, 0]
        res[d["classes"][k]] = {
            "n_test": int(len(q)), "n_real_train": int(len(real)), "n_synthetic": int(len(syn)),
            "share_nearest_is_synthetic": round(float(np.mean(ds < dr)), 4),
            "median_dist_nearest_real": round(float(np.median(dr)), 4),
            "median_dist_nearest_synthetic": round(float(np.median(ds)), 4),
            "share_exact_match_real": round(float(np.mean(dr == 0)), 4),
            "share_exact_match_synthetic": round(float(np.mean(ds == 0)), 4)}
    return res

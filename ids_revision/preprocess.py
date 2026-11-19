"""Stage 5: training-only preprocessing and feature engineering.

Every learned step is fitted on the TRAINING rows of one split and then applied unchanged to validation
and test rows. All models receive the same encoded matrix.

Pipeline (fit on training rows only):
  1. select the input columns of a feature variant (main space B, or an ablation variant);
  2. drop columns that are constant in training;
  3. drop redundant columns: |Pearson r| >= REDUNDANT_R on training rows (first column in schema order kept);
  4. encode:
       TCP flag bitmasks  -> 8 binary flag bits each (fixed, not learned)
       port columns       -> one-hot of ports holding >= PORT_MIN_SHARE of training rows (max PORT_TOP_K)
                             + 'other' + IANA range bucket (well-known / registered / dynamic)
       categorical codes  -> one-hot of levels with >= CAT_MIN_COUNT training rows + 'other'
       numeric columns    -> sign(x)*log1p(|x|), then standardised with training mean / SD
Unseen or rare levels map to 'other'. Nothing is refitted after resampling (Stage 7 resamples the
already-transformed training matrix).
"""
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .splits import load_split
from .utils import ensure_dir, load_json, save_csv, save_json

REDUNDANT_R = 0.99999
CAT_MIN_COUNT = 100
PORT_MIN_SHARE = 0.001
PORT_TOP_K = 50
FLAG_COLS = {"TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS"}
FLAG_BITS = ["FIN", "SYN", "RST", "PSH", "ACK", "URG", "ECE", "CWR"]
PORT_COLS = {"L4_SRC_PORT", "L4_DST_PORT"}
CATEGORICAL = {
    "netflow": ["PROTOCOL", "L7_PROTO", "ICMP_TYPE", "ICMP_IPV4_TYPE", "DNS_QUERY_TYPE", "FTP_COMMAND_RET_CODE"],
    "ciciot": ["Protocol Type"],
}
# Feature variants (approved in Stage 3/5). Port ablation = 4-way design requested by the reviewers.
VARIANTS = {
    "netflow": {
        "main":       {"add": [], "drop": []},                                  # space B: dst port in, src port out
        "all_ports":  {"add": ["L4_SRC_PORT"], "drop": []},
        "no_dst":     {"add": ["L4_SRC_PORT"], "drop": ["L4_DST_PORT"]},
        "no_ports":   {"add": [], "drop": ["L4_DST_PORT"]},
        "no_ttl":     {"add": [], "drop": ["MIN_TTL", "MAX_TTL"]},
    },
    "ciciot": {
        "main":        {"add": [], "drop": []},
        "no_artefact": {"add": [], "drop": ["IAT", "Time_To_Live"]},
    },
}


ICMP_PROTOCOLS = (1, 58)          # ICMP, ICMPv6
ICMP_FIELDS = ("ICMP_TYPE", "ICMP_IPV4_TYPE")


def sanitize(X: pd.DataFrame) -> pd.DataFrame:
    """Fixed, non-learned semantic rule applied identically to every partition:
    ICMP type/code fields are undefined for non-ICMP flows, so they are set to 0 there.
    (Stage 5 diagnostic: 91.4 % of non-ICMP flows in NF-UNSW-NB15-v3, 0.7 % in NF-BoT-IoT-v3 and 3.6 % in
    NF-ToN-IoT-v3 carried non-zero values, mostly multiples of 256, of unknown origin.)"""
    fields = [c for c in ICMP_FIELDS if c in X.columns]
    if not fields or "PROTOCOL" not in X.columns:
        return X
    X = X.copy()
    non_icmp = ~X["PROTOCOL"].isin(ICMP_PROTOCOLS).to_numpy()
    for c in fields:
        X.loc[non_icmp, c] = 0.0
    return X


def variant_columns(schema, variant):
    v = VARIANTS[schema["kind"]][variant]
    cols = [c for c in schema["space_B"] if c not in v["drop"]]   # dropping an absent column is a no-op
    for c in v["add"]:
        if c not in schema["candidate_features"]:
            raise RuntimeError(f"Variant {variant} needs column {c}, absent from the working set.")
        if c not in cols:
            cols.append(c)
    order = {c: i for i, c in enumerate(schema["candidate_features"])}
    return sorted(cols, key=order.get)


def _slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def _digest_params(obj):
    return hashlib.sha256(pickle.dumps(obj, protocol=4)).hexdigest()


class Preprocessor:
    def __init__(self, kind, columns):
        self.kind = kind
        self.columns = list(columns)
        self.fitted = False

    # ------------------------------------------------------------------ fit (training rows only)
    def fit(self, Xtr: pd.DataFrame):
        if list(Xtr.columns) != self.columns:
            raise RuntimeError("fit: column mismatch")
        Xtr = sanitize(Xtr)
        n = len(Xtr)
        log = {"n_train_rows": n, "input_columns": list(self.columns)}
        # 2. constant columns
        nun = Xtr.nunique()
        const = [c for c in self.columns if nun[c] <= 1]
        keep = [c for c in self.columns if c not in const]
        # 3. redundant columns
        A = Xtr[keep].to_numpy(dtype=np.float64)
        with np.errstate(all="ignore"):
            R = np.corrcoef(A, rowvar=False)
        R = np.nan_to_num(R)
        redundant, kept = {}, []
        for j, c in enumerate(keep):
            dup_of = next((keep[i] for i in range(j) if keep[i] in kept and abs(R[i, j]) >= REDUNDANT_R), None)
            if dup_of:
                redundant[c] = dup_of
            else:
                kept.append(c)
        # 4. encoders
        cats = set(CATEGORICAL[self.kind])
        self.spec = []          # list of (column, type, params)
        for c in kept:
            v = Xtr[c].to_numpy()
            if c in FLAG_COLS:
                if np.nanmax(v) > 255:
                    raise RuntimeError(f"{c} has values > 255; flag decoding would be incomplete.")
                self.spec.append((c, "flags", {}))
            elif c in PORT_COLS:
                vc = pd.Series(v).value_counts()
                top = vc[vc >= PORT_MIN_SHARE * n].index[:PORT_TOP_K]
                self.spec.append((c, "port", {"levels": sorted(float(x) for x in top)}))
            elif c in cats:
                vc = pd.Series(v).value_counts()
                lev = sorted(float(x) for x in vc[vc >= CAT_MIN_COUNT].index)
                self.spec.append((c, "onehot", {"levels": lev}))
            else:
                z = _slog(v.astype(np.float64))
                mu, sd = float(z.mean()), float(z.std())
                self.spec.append((c, "numeric", {"mean": mu, "sd": sd if sd > 0 else 1.0}))
        self.feature_names, self.groups = self._names()
        self.fitted = True
        log.update(dropped_constant=const, dropped_redundant=redundant, n_output_features=len(self.feature_names),
                   encoders={c: (t, len(p.get("levels", [])) if t in ("onehot", "port") else None)
                             for c, t, p in self.spec})
        self.fit_log = log
        self.param_digest = _digest_params(self.spec)
        return self

    def _names(self):
        names, groups = [], {}
        for c, t, p in self.spec:
            start = len(names)
            if t == "numeric":
                names.append(c)
            elif t == "flags":
                names += [f"{c}={b}" for b in FLAG_BITS]
            elif t == "onehot":
                names += [f"{c}={_fmt(l)}" for l in p["levels"]] + [f"{c}=other"]
            elif t == "port":
                names += [f"{c}={int(l)}" for l in p["levels"]] + [f"{c}=other",
                                                                    f"{c}_range=well_known", f"{c}_range=registered",
                                                                    f"{c}_range=dynamic"]
            groups[c] = {"type": t, "start": start, "stop": len(names)}
        return names, groups

    # ------------------------------------------------------------------ transform (any partition)
    def transform(self, X: pd.DataFrame, categorical_only=False) -> np.ndarray:
        """categorical_only=True encodes only the one-hot / flag / port blocks (numeric columns left at 0);
        used by SMOTENC, which resamples the original categorical values."""
        if not self.fitted:
            raise RuntimeError("transform before fit")
        before = self.param_digest
        X = sanitize(X)
        out = np.zeros((len(X), len(self.feature_names)), dtype=np.float32)
        for c, t, p in self.spec:
            if categorical_only and t == "numeric":
                continue
            g = self.groups[c]
            v = X[c].to_numpy()
            if t == "numeric":
                out[:, g["start"]] = ((_slog(v.astype(np.float64)) - p["mean"]) / p["sd"]).astype(np.float32)
            elif t == "flags":
                iv = v.astype(np.int64)
                for b in range(8):
                    out[:, g["start"] + b] = (iv >> b) & 1
            else:
                lev = np.asarray(p["levels"], dtype=np.float64)
                pos = np.searchsorted(lev, v)
                hit = (pos < len(lev)) & (lev[np.minimum(pos, max(len(lev) - 1, 0))] == v) if len(lev) else \
                    np.zeros(len(v), bool)
                rows = np.arange(len(v))
                out[rows[hit], g["start"] + pos[hit]] = 1.0
                out[rows[~hit], g["start"] + len(lev)] = 1.0
                if t == "port":
                    base = g["start"] + len(lev) + 1
                    rng_idx = np.where(v <= 1023, 0, np.where(v <= 49151, 1, 2))
                    out[rows, base + rng_idx] = 1.0
        if _digest_params(self.spec) != before:
            raise RuntimeError("Fitted parameters changed during transform - leakage guard triggered.")
        if not np.isfinite(out).all():
            raise RuntimeError("Non-finite values after transformation.")
        return out

    def categorical_index_groups(self):
        """Column index ranges of one-hot / flag / port blocks (needed by SMOTENC in Stage 7)."""
        return {c: (g["start"], g["stop"]) for c, g in self.groups.items() if g["type"] != "numeric"}


def _fmt(x):
    return str(int(x)) if float(x).is_integer() else f"{x:g}"


# ------------------------------------------------------------------ data access
_CACHE = {}


def load_workset(name):
    if name not in _CACHE:
        root = C.PROJECT_ROOT / "datasets" / name
        _CACHE.clear()     # keep at most one working set in memory
        _CACHE[name] = (pd.read_parquet(root / "workset" / "features.parquet"), load_json(root / "schema.json"))
    return _CACHE[name]


def label_encoding(name, task="label"):
    """Fixed class list per dataset/task (sorted names), saved once; identical for every split and model."""
    root = C.PROJECT_ROOT / "datasets" / name
    p = root / "preproc" / f"classes_{task}.json"
    feats, _ = load_workset(name)
    classes = sorted(pd.unique(feats[task].astype(str)))
    old = load_json(p)
    if old is not None and old != classes:
        raise RuntimeError(f"Class list for {name}/{task} changed since it was first saved.")
    save_json(classes, p)
    return classes


def prepare_split(name, seed, variant="main", task="label", save=True):
    """Fit the preprocessor on the training rows of split `seed`, transform all three partitions.
    Returns dict with Xtr, Xva, Xte (float32), ytr, yva, yte (int), indices, ambiguous masks and the preprocessor."""
    feats, schema = load_workset(name)
    tr, va, te = load_split(C.PROJECT_ROOT / "datasets" / name, seed)
    cols = fs_columns(name, seed, int(variant[2:])) if variant.startswith("fs") else variant_columns(schema, variant)
    pp = Preprocessor(schema["kind"], cols).fit(feats.iloc[tr][cols])
    X = {k: pp.transform(feats.iloc[ix][cols]) for k, ix in (("tr", tr), ("va", va), ("te", te))}
    classes = label_encoding(name, task)
    lut = {c: i for i, c in enumerate(classes)}
    y = feats[task].astype(str).map(lut).to_numpy().astype(np.int64)
    amb = feats["ambiguous"].to_numpy().astype(bool)
    out = dict(Xtr=X["tr"], Xva=X["va"], Xte=X["te"], ytr=y[tr], yva=y[va], yte=y[te],
               idx_tr=tr, idx_va=va, idx_te=te, amb_te=amb[te], amb_va=amb[va],
               classes=classes, pp=pp, variant=variant, task=task, seed=seed, dataset=name)
    if save:
        d = ensure_dir(C.PROJECT_ROOT / "datasets" / name / "preproc" / variant / f"s{seed}")
        with open(d / ".preprocessor.pkl.tmp", "wb") as f:
            pickle.dump(pp, f, protocol=4)
        (d / ".preprocessor.pkl.tmp").replace(d / "preprocessor.pkl")
        save_json({**pp.fit_log, "feature_names": pp.feature_names, "groups": pp.groups,
                   "param_digest": pp.param_digest, "train_index_sha256":
                   hashlib.sha256(tr.astype(np.int64).tobytes()).hexdigest()}, d / "fit_log.json")
    return out


# ------------------------------------------------------------------ Stage 5 verification run
def verify_preprocessing(name, seeds=None, variants=None, logger=None, out_name="T_preprocessing_verification.csv"):
    """Fit/transform every requested split and variant and record the checks in one table."""
    _, schema = load_workset(name)
    seeds = list(C.SPLIT_SEEDS if seeds is None else seeds)
    variants = variants or list(VARIANTS[schema["kind"]])
    rows = []
    tasks = ["label"] + (["cat8"] if schema["kind"] == "ciciot" else [])
    for variant in variants:
        for seed in seeds:
            for task in tasks:
                d = prepare_split(name, seed, variant, task, save=(task == "label"))
                pp = d["pp"]
                num = [g for g in pp.groups.values() if g["type"] == "numeric"]
                ix = np.concatenate([np.arange(g["start"], g["stop"]) for g in num]) if num else np.array([], int)
                mu = np.abs(d["Xtr"][:, ix].mean(0)).max() if len(ix) else 0.0
                sd = np.abs(d["Xtr"][:, ix].std(0) - 1).max() if len(ix) else 0.0
                other = {}
                for c, g in pp.groups.items():
                    if g["type"] in ("onehot", "port"):
                        oc = g["stop"] - 1 - (3 if g["type"] == "port" else 0)
                        other[c] = round(100 * float(d["Xte"][:, oc].mean()), 2)
                rows.append(dict(
                    dataset=name, variant=variant, seed=seed, task=task, n_classes=len(d["classes"]),
                    n_input_cols=len(pp.columns), n_output_features=len(pp.feature_names),
                    dropped_constant=";".join(pp.fit_log["dropped_constant"]),
                    dropped_redundant=";".join(f"{k}~{v}" for k, v in pp.fit_log["dropped_redundant"].items()),
                    n_train=len(d["ytr"]), n_val=len(d["yva"]), n_test=len(d["yte"]),
                    test_ambiguous=int(d["amb_te"].sum()),
                    max_abs_train_mean_numeric=round(float(mu), 6), max_abs_train_sd_minus1=round(float(sd), 6),
                    pct_test_in_other_level=json.dumps(other)))
                if logger:
                    logger.info(f"[stage5] {name} {variant} s{seed} {task}: {len(pp.columns)} cols -> "
                                f"{len(pp.feature_names)} features")
    tab = pd.DataFrame(rows)
    save_csv(tab, C.PROJECT_ROOT / "datasets" / name / "reports" / out_name)
    return tab


def fs_columns(name, seed, percent):
    """Stage 8 feature selection: the top `percent` % of the 'main' input variables ranked by mutual information
    computed on the TRAINING rows of split `seed` only (validation/test rows never used). Schema order kept."""
    import math
    _, schema = load_workset(name)
    f = C.PROJECT_ROOT / "datasets" / name / "reports" / f"T_mi_ranking_s{seed}_main.csv"
    tab = pd.read_csv(f) if f.exists() else mi_ranking(name, seed)
    keep = set(tab["feature"].head(max(1, math.ceil(len(tab) * percent / 100))))
    return [c for c in variant_columns(schema, "main") if c in keep]


def mi_ranking(name, seed=0, sample_per_class=20_000, variant="main"):
    """Mutual-information ranking of ORIGINAL features, computed on training rows of one split only
    (input to experiment B7; selection itself happens inside each training split in Stage 8)."""
    from sklearn.feature_selection import mutual_info_classif
    feats, schema = load_workset(name)
    tr, _, _ = load_split(C.PROJECT_ROOT / "datasets" / name, seed)
    cols = variant_columns(schema, variant)
    y = feats["label"].astype(str).to_numpy()[tr]
    rng = np.random.default_rng(C.WORKSET_SEED + seed)
    pick = np.concatenate([rng.permutation(np.flatnonzero(y == k))[:sample_per_class] for k in np.unique(y)])
    Xs = sanitize(feats.iloc[tr[pick]][cols])
    discrete = np.array([c in FLAG_COLS or c in PORT_COLS or c in CATEGORICAL[schema["kind"]] for c in cols])
    A = Xs.to_numpy().astype(np.float64)
    for j in np.flatnonzero(discrete):          # discrete codes -> integer category ids
        A[:, j] = pd.factorize(A[:, j], sort=True)[0]
    mi = mutual_info_classif(A, y[pick], discrete_features=discrete, random_state=0)
    tab = pd.DataFrame({"feature": cols, "mutual_information": mi, "discrete": discrete}) \
        .sort_values("mutual_information", ascending=False).reset_index(drop=True)
    tab["rank"] = np.arange(1, len(tab) + 1)
    save_csv(tab, C.PROJECT_ROOT / "datasets" / name / "reports" / f"T_mi_ranking_s{seed}_{variant}.csv")
    return tab

# ==== Round-2 audit (Reviewer 6, comment 1): tuning/test overlap and re-evaluation ====
# Uses only files already on Drive: frozen splits, working-set labels and saved predictions. No training.
import json, itertools, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.metrics import f1_score

ROOT = Path("/content/drive/MyDrive/IDS_Revision")
OUT = ROOT / "reports_round2"; OUT.mkdir(exist_ok=True)
DATASETS = ["CICIoT2023", "NF-BoT-IoT-v3", "NF-ToN-IoT-v3", "NF-UNSW-NB15-v3"]
MODELS = ["lr", "dt", "rf", "xgb", "lgbm", "mlp_s", "mlp_s_wide", "mlp_d"]
FACT = [f"f8_d{d}_bn{b}_do{o}__{i}__f8" for d, b, o, i in itertools.product((2, 4), (0, 1), (0, 1), ("none", "smote"))]
HPO_MAX_TRAIN = 200_000

def hpo_subsample(y, max_rows, seed=0):            # identical to ids_revision/hpo.py
    counts = np.bincount(y)
    if counts.sum() <= max_rows:
        return np.arange(len(y))
    lo, hi = 0, counts.max()
    while lo < hi:
        q = (lo + hi + 1) // 2
        if np.minimum(counts, q).sum() <= max_rows: lo = q
        else: hi = q - 1
    rng = np.random.default_rng(seed)
    idx = [rng.permutation(np.flatnonzero(y == k))[:lo] for k in range(len(counts))]
    return np.sort(np.concatenate(idx))

def split(ds, k):
    z = np.load(ROOT / "datasets" / ds / "splits" / f"split_s{k}.npz")
    return z["train"], z["val"], z["test"]

def macro_f1(yt, yp):
    return f1_score(yt, yp, labels=np.unique(yt), average="macro", zero_division=0)

def nb_test(d, ratio):                             # Nadeau-Bengio corrected resampled t-test
    J, m, v = len(d), d.mean(), d.var(ddof=1)
    se = np.sqrt((1 / J + ratio) * v); h = stats.t.ppf(0.975, J - 1) * se
    p = 2 * stats.t.sf(abs(m / se), J - 1) if se > 0 else np.nan
    return m, m - h, m + h, p

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    v = np.maximum.accumulate(np.minimum(1, (m - np.arange(m)) * p[o])); out = np.empty(m); out[o] = v
    return out

overlap, runs = [], []
for ds in DATASETS:
    y = pd.read_parquet(ROOT / "datasets" / ds / "workset" / "features.parquet", columns=["label"])["label"].astype(str)
    lut = {c: i for i, c in enumerate(sorted(y.unique()))}
    y = y.map(lut).to_numpy().astype(np.int64)
    tr0, va0, te0 = split(ds, 0)
    hpo_rows = tr0[hpo_subsample(y[tr0], HPO_MAX_TRAIN, seed=0)]
    chk = json.load(open(ROOT / "hpo" / ds / "label" / "mlp_d_best.json"))["hpo_train_rows"]
    assert chk == len(hpo_rows), f"{ds}: HPO subsample size {len(hpo_rows)} != recorded {chk}"
    excl_hpo = np.union1d(hpo_rows, va0)            # data that chose the hyperparameters of every model
    excl_all = np.union1d(tr0, va0)                 # adds the rows that trained the factorial LR candidates
    for k in range(5):
        tr, va, te = split(ds, k)
        a, b, c = np.isin(te, hpo_rows), np.isin(te, va0), np.isin(te, tr0)
        overlap.append(dict(dataset=ds, split=k, n_test=len(te), in_hpo_train_sample=int(a.sum()), in_val0=int(b.sum()),
                            in_hpo_any=int((a | b).sum()), in_train0_or_val0=int((c | b).sum()),
                            kept_models=int((~(a | b)).sum()), kept_factorial=int((~(c | b)).sum()), n_train=len(tr)))
        keep = {"models": ~np.isin(te, excl_hpo), "factorial": ~np.isin(te, excl_all)}
        for fam, cfgs in (("models", [f"{m}__none" for m in MODELS]), ("factorial", FACT)):
            for cfg in cfgs:
                f = ROOT / "results" / ds / "label" / "main" / cfg / f"s{k}" / "preds.npz"
                if not f.exists():
                    runs.append(dict(dataset=ds, family=fam, config=cfg, split=k, missing=True)); continue
                z = np.load(f); assert np.array_equal(z["idx_te"], te), f"{f}: test indices differ"
                yt, yp, m = z["y_true"], z["y_pred"], keep[fam]
                runs.append(dict(dataset=ds, family=fam, config=cfg, split=k, missing=False,
                                 n_full=len(yt), n_restricted=int(m.sum()),
                                 classes_restricted=len(np.unique(yt[m])),
                                 macro_f1_full=macro_f1(yt, yp), macro_f1_restricted=macro_f1(yt[m], yp[m])))
    print(ds, "done")

ov = pd.DataFrame(overlap); R = pd.DataFrame(runs)
ov.to_csv(OUT / "R2_overlap_counts.csv", index=False); R.to_csv(OUT / "R2_restricted_runs.csv", index=False)
print(ov.to_string()); print("missing preds:", int(R.missing.sum()))

# model comparisons against MLP-D (+ MLP-D vs MLP-S-wide), full and restricted tests
tests = []
for ds in DATASETS:
    g = R[(R.dataset == ds) & (R.family == "models")]
    o = ov[ov.dataset == ds]
    for col, ratio in (("macro_f1_full", (o.n_test / o.n_train).mean()), ("macro_f1_restricted", (o.kept_models / o.n_train).mean())):
        P = g.pivot(index="split", columns="config", values=col)
        rows = []
        for a, b in [(f"{m}__none", "mlp_d__none") for m in MODELS if m != "mlp_d"] + [("mlp_d__none", "mlp_s_wide__none")]:
            m_, lo, hi, p = nb_test((P[a] - P[b]).to_numpy(), ratio)
            rows.append(dict(dataset=ds, test_set=col.replace("macro_f1_", ""), A=a, B=b, diff=m_, ci_low=lo, ci_high=hi, p=p))
        ph = holm([r["p"] for r in rows[:-1]])
        for r, q in zip(rows[:-1], ph): r["p_holm"] = q
        rows[-1]["p_holm"] = rows[-1]["p"]
        tests += rows
T = pd.DataFrame(tests); T.to_csv(OUT / "R2_model_tests.csv", index=False)

# factorial effects (same OLS model as stage8.factorial_effects), full and restricted tests
FACTORS = ["depth", "bn", "dropout", "smote"]
eff = []
F = R[(R.family == "factorial") & (~R.missing)].copy()
F["depth"] = F.config.str[4].astype(int).eq(4) * 2 - 1
F["bn"] = F.config.str.extract(r"_bn(\d)")[0].astype(int) * 2 - 1
F["dropout"] = F.config.str.extract(r"_do(\d)")[0].astype(int) * 2 - 1
F["smote"] = F.config.str.contains("__smote__").astype(int) * 2 - 1
for ds, g in F.groupby("dataset"):
    seeds = sorted(g.split.unique())
    for col in ("macro_f1_full", "macro_f1_restricted"):
        cols = [(g.split == s).astype(float).to_numpy() for s in seeds]
        terms = FACTORS + [f"{a} x {b}" for a, b in itertools.combinations(FACTORS, 2)]
        cols += [np.prod([g[p].to_numpy(float) for p in t.split(" x ")], axis=0) for t in terms]
        X = np.column_stack(cols); yv = g[col].to_numpy(float)
        beta, *_ = np.linalg.lstsq(X, yv, rcond=None); res = yv - X @ beta
        dfree = len(yv) - X.shape[1]; cov = (res @ res / dfree) * np.linalg.inv(X.T @ X); tq = stats.t.ppf(0.975, dfree)
        rows = []
        for i, t in enumerate(terms, start=len(seeds)):
            est, se = 2 * beta[i], 2 * np.sqrt(cov[i, i])
            rows.append(dict(dataset=ds, test_set=col.replace("macro_f1_", ""), effect=t, estimate=est,
                             ci_low=est - tq * se, ci_high=est + tq * se, p=2 * stats.t.sf(abs(est / se), dfree)))
        ph = holm([r["p"] for r in rows])
        for r, q in zip(rows, ph): r["p_holm"] = q
        eff += rows
E = pd.DataFrame(eff); E.to_csv(OUT / "R2_factorial_effects.csv", index=False)

pd.set_option("display.width", 220)
print(T[T.A.isin(["rf__none", "xgb__none", "lgbm__none", "mlp_d__none"])].round(4).to_string())
print(E[~E.effect.str.contains(" x ")].round(4).to_string())
import shutil; shutil.make_archive(str(ROOT / "reports_round2"), "zip", OUT)
print("Saved:", ROOT / "reports_round2.zip")

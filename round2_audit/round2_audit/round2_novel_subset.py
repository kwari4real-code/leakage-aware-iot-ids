# Round-2 analysis (Reviewer 6, comment 2): shared input vectors and model comparisons on novel test flows.
# Reads only the per-run metrics.json/config.json files of the released run folders (runs.zip). No training.
# Usage: python round2_novel_subset.py /path/to/runs   -> writes three CSV files to the current folder
import sys, json, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats

R = Path(sys.argv[1] if len(sys.argv) > 1 else "runs")
DS = ["CICIoT2023", "NF-BoT-IoT-v3", "NF-ToN-IoT-v3", "NF-UNSW-NB15-v3"]
MODELS = ["lr", "dt", "rf", "xgb", "lgbm", "mlp_s", "mlp_s_wide", "mlp_d"]

rows = []
for d in DS:
    for m in MODELS:
        for s in range(5):
            p = R / d / "label" / "main" / f"{m}__none" / f"s{s}"
            j = json.load(open(p / "metrics.json")); c = json.load(open(p / "config.json"))
            rows.append(dict(dataset=d, model=m, split=s, full=j["full"]["macro_f1"], novel=j["novel"]["macro_f1"],
                             n=j["full"]["n"], n_novel=j["novel"]["n"], n_train=c["n_train"], n_test=c["n_test"]))
df = pd.DataFrame(rows)

def nb(dv, ratio):                                   # Nadeau-Bengio corrected resampled t-test
    J, m, v = len(dv), dv.mean(), dv.var(ddof=1)
    se = np.sqrt((1 / J + ratio) * v); h = stats.t.ppf(.975, J - 1) * se
    return m, m - h, m + h, 2 * stats.t.sf(abs(m / se), J - 1)

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    v = np.maximum.accumulate(np.minimum(1, (m - np.arange(m)) * p[o])); out = np.empty(m); out[o] = v
    return out

res = []
for d in DS:
    g = df[df.dataset == d]; ratio = (g.n_test / g.n_train).mean()
    for col in ["full", "novel"]:
        P = g.pivot(index="split", columns="model", values=col); out = []
        for a, b in [(x, "mlp_d") for x in MODELS if x != "mlp_d"] + [("mlp_d", "mlp_s_wide")]:
            m_, lo, hi, p = nb((P[a] - P[b]).to_numpy(), ratio)
            out.append(dict(dataset=d, subset=col, A=a, B=b, diff=m_, ci_low=lo, ci_high=hi, p=p))
        for o, q in zip(out[:-1], holm([o["p"] for o in out[:-1]])): o["p_holm"] = q
        out[-1]["p_holm"] = out[-1]["p"]
        res += out

share = df.groupby(["dataset", "split"]).agg(n=("n", "first"), n_novel=("n_novel", "first")).reset_index()
share["shared"] = share.n - share.n_novel; share["pct"] = 100 * share.shared / share.n
pd.DataFrame(res).to_csv("novel_model_tests.csv", index=False)
share.to_csv("shared_vectors.csv", index=False)
df.groupby(["dataset", "model"])[["full", "novel"]].mean().reset_index().to_csv("novel_means.csv", index=False)
print(share.groupby("dataset")[["shared", "pct"]].agg(["min", "max"]).round(2))

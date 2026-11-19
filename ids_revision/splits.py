"""Stage 4.6: five frozen, stratified 64/16/20 partitions per dataset.

Every later experiment reads these index files, so all models and configurations are compared on
identical rows (required for the paired statistical tests). Splits are created once; afterwards the
code only verifies them against their recorded SHA-256 and never regenerates them.
Indices are positions in workset/features.parquet (which is sorted by row_id).
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C
from .audit import fingerprint
from .utils import load_json, save_csv, save_json, save_npz


def _digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a, dtype=np.int64).tobytes())
    return h.hexdigest()


def load_split(root, seed):
    root = Path(root)
    man = load_json(root / "splits" / "manifest.json")
    z = np.load(root / "splits" / f"split_s{seed}.npz")
    tr, va, te = z["train"], z["val"], z["test"]
    if _digest(tr, va, te) != man["splits"][str(seed)]["sha256"]:
        raise RuntimeError(f"Split s{seed} does not match its recorded checksum - do not use.")
    return tr, va, te


def make_splits(spec, root, schema, logger, allow_duplicates=False):
    root = Path(root)
    feats = pd.read_parquet(root / "workset" / "features.parquet")
    y = feats["label"].to_numpy().astype(str)
    n = len(y)
    classes, counts = np.unique(y, return_counts=True)
    man_path = root / "splits" / "manifest.json"
    man = load_json(man_path) or {"n_rows": int(n), "test_frac": C.TEST_FRAC, "val_frac_of_rest": C.VAL_FRAC,
                                  "stratify_on": "label", "splits": {}}
    if man["n_rows"] != n:
        raise RuntimeError("Working set size changed after splits were created.")

    rows = []
    for seed in C.SPLIT_SEEDS:
        p = root / "splits" / f"split_s{seed}.npz"
        if str(seed) in man["splits"] and p.exists():
            tr, va, te = load_split(root, seed)
        else:
            idx = np.arange(n)
            rest, te = train_test_split(idx, test_size=C.TEST_FRAC, stratify=y, random_state=seed)
            tr, va = train_test_split(rest, test_size=C.VAL_FRAC, stratify=y[rest], random_state=10_000 + seed)
            tr, va, te = np.sort(tr), np.sort(va), np.sort(te)
            save_npz(p, train=tr, val=va, test=te)
            man["splits"][str(seed)] = {"sha256": _digest(tr, va, te), "n_train": len(tr), "n_val": len(va),
                                        "n_test": len(te)}
            save_json(man, man_path)
        # integrity checks
        allidx = np.concatenate([tr, va, te])
        if len(np.unique(allidx)) != n or len(allidx) != n:
            raise RuntimeError(f"Split s{seed}: partitions overlap or do not cover the working set.")
        for part, ix in (("train", tr), ("val", va), ("test", te)):
            c = pd.Series(y[ix]).value_counts()
            missing = [k for k in classes if k not in c.index]
            if missing:
                raise RuntimeError(f"Split s{seed} {part} lacks classes {missing}")
            for k in classes:
                rows.append((seed, part, k, int(c[k])))
    tab = pd.DataFrame(rows, columns=["seed", "partition", "class", "rows"]) \
        .pivot_table(index="class", columns=["seed", "partition"], values="rows")
    tab.columns = [f"s{s}_{p}" for s, p in tab.columns]
    save_csv(tab.reset_index(), root / "reports" / "T_split_class_counts.csv")

    # cross-partition duplicate audit (space B must be zero; space C quantifies ablation risk)
    X = feats[schema["candidate_features"]]
    hb = fingerprint(X, schema["space_B"])
    hc = fingerprint(X, schema["space_C"])
    keyb = hb[0] ^ (hb[1] << np.uint64(1))
    lab_hash = pd.util.hash_array(y.astype(object)).astype(np.uint64)
    keyb_l = pd.util.hash_pandas_object(pd.DataFrame({"x": keyb, "l": lab_hash}), index=False).to_numpy()
    keyc = pd.Series(list(zip(hc[0], hc[1])))
    out, dup_frac = [], {}
    for seed in C.SPLIT_SEEDS:
        tr, va, te = load_split(root, seed)
        b_overlap = int(np.isin(keyb_l[te], keyb_l[tr]).sum())
        if b_overlap and not allow_duplicates:
            raise RuntimeError(f"s{seed}: {b_overlap} test rows duplicate a training row (same vector, same label) "
                               "in space B - dedup failed.")
        dup_frac[seed] = b_overlap / len(te)
        amb_cross = np.isin(keyb[te], keyb[tr])       # same vector in train but with another label
        amb_by_class = {k: int((amb_cross & (y[te] == k)).sum()) for k in classes}
        trc = pd.DataFrame({"k": keyc.iloc[tr].to_numpy(), "lab": y[tr]})
        lab_by_key = trc.groupby("k")["lab"].agg(lambda s: set(s))
        tek = keyc.iloc[te].to_numpy()
        in_train = pd.Series(tek).isin(lab_by_key.index).to_numpy()
        diff_label = np.array([k in lab_by_key.index and (lab_by_key[k] - {l}) != set()
                               for k, l in zip(tek, y[te])]) if in_train.any() else np.zeros(len(te), bool)
        for k in classes:
            m = y[te] == k
            out.append((seed, k, int(m.sum()), amb_by_class[k], int((in_train & m).sum()),
                        int((diff_label & m).sum())))
    cd = pd.DataFrame(out, columns=["seed", "class", "test_rows",
                                    "test_rows_ambiguous_with_train_spaceB",
                                    "test_rows_with_spaceC_duplicate_in_train",
                                    "of_which_train_copy_has_other_label"])
    cd["pct_dup_spaceC"] = 100 * cd["test_rows_with_spaceC_duplicate_in_train"] / cd["test_rows"]
    save_csv(cd, root / "reports" / "T_split_crossdup_spaceC.csv")
    save_json({str(k): v for k, v in dup_frac.items()}, root / "reports" / "split_exact_duplicate_share.json")
    logger.info(f"[splits] {len(C.SPLIT_SEEDS)} splits verified; zero (vector, label) overlap; "
                f"test rows ambiguous with train (space B) = {cd['test_rows_ambiguous_with_train_spaceB'].sum() / cd['test_rows'].sum():.2%}; "
                f"space-C duplicate share = {cd['test_rows_with_spaceC_duplicate_in_train'].sum() / cd['test_rows'].sum():.2%}")
    return man

"""Export the frozen split identifiers and the per-run result files from a completed project folder.

Run once on Google Colab (or locally) after the pipeline has finished, then add the exported folders to the
repository. Nothing in the raw datasets is copied: only row identifiers, labels, split checksums and the small
text files each run wrote.

    python tools/export_from_drive.py --project /content/drive/MyDrive/IDS_Revision --out /content/repo_export

Writes:
    <out>/splits/<dataset>/manifest.json            SHA-256 of every frozen split (checked by load_split)
    <out>/splits/<dataset>/workset_row_ids.csv.gz   row_id,label of the working set, sorted by row_id
    <out>/split_indices/<dataset>/split_s<k>.npz    train/val/test positions (large; not stored in the repository)
    <out>/runs/<dataset>/.../{config.json, metrics.json, per_class.csv, confusion.csv, history.csv}
    <out>/results/posthoc_*.csv

row_id = (index of the raw file << 40) + (0-based row number within that file). Raw files are indexed in sorted
order of their names within each dataset (ids_revision/sources.py), so every working-set flow can be traced to one
line of one raw file; provenance/raw_checksums.json lists the files and their SHA-256 checksums.
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd

RUN_FILES = ("config.json", "metrics.json", "per_class.csv", "confusion.csv", "history.csv", "PREDS_LOST.txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True, help="the PROJECT_ROOT used for the experiments")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    proj, out = Path(a.project), Path(a.out)

    n_ds = 0
    for ds in sorted((proj / "datasets").iterdir()):
        sp = ds / "splits"
        if not (sp / "manifest.json").exists():
            continue
        n_ds += 1
        dst = out / "splits" / ds.name
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sp / "manifest.json", dst / "manifest.json")
        ws = pd.read_parquet(ds / "workset" / "features.parquet", columns=["row_id", "label"])
        ws.sort_values("row_id").to_csv(dst / "workset_row_ids.csv.gz", index=False, compression="gzip")
        big = out / "split_indices" / ds.name
        big.mkdir(parents=True, exist_ok=True)
        for f in sp.glob("split_s*.npz"):
            shutil.copy2(f, big / f.name)
        print(f"[splits] {ds.name}: {len(ws):,} working-set rows")

    n_runs = 0
    res = proj / "results"
    for mj in res.rglob("metrics.json"):
        rel = mj.parent.relative_to(res)
        dst = out / "runs" / rel
        dst.mkdir(parents=True, exist_ok=True)
        for name in RUN_FILES:
            if (mj.parent / name).exists():
                shutil.copy2(mj.parent / name, dst / name)
        n_runs += 1
    (out / "results").mkdir(parents=True, exist_ok=True)
    for f in res.glob("posthoc_*.csv"):
        shutil.copy2(f, out / "results" / f.name)
    if (res / "summary_runs.csv").exists():
        shutil.copy2(res / "summary_runs.csv", out / "results" / "summary_runs.csv")

    for kind in ("runs", "splits", "split_indices"):
        p = out / kind
        if p.exists():
            shutil.make_archive(str(out / kind), "zip", root_dir=out, base_dir=kind)
    print(f"[export] {n_ds} dataset folders, {n_runs} runs -> {out}")
    print(f"[export] archives: {', '.join(str(p.name) for p in out.glob('*.zip'))}")


if __name__ == "__main__":
    main()

"""Stage 4 orchestration: one call per dataset; every step resumes from its last completed point.

    run_stage4("NF-UNSW-NB15-v3", "/content/drive/MyDrive/.../NF-UNSW-NB15-v3.zip")

Steps and markers (state/<step>.done):
  schema -> pass1 -> dedup -> pass2 -> assemble -> eda -> splits
If Colab disconnects, re-run the same cell: finished steps are skipped and the interrupted step
continues from its last saved chunk.
"""
import shutil
import zipfile
from pathlib import Path

import pandas as pd

from . import config as C
from .audit import build_schema, run_pass1
from .dedup import run_dedup
from .eda import run_eda
from .extract import assemble, run_pass2
from .splits import make_splits
from .sources import discover_sources
from .utils import Stages, df_markdown, env_manifest, get_logger, load_json, save_json


def dataset_root(name):
    return C.PROJECT_ROOT / "datasets" / name


def run_stage4(name, path=None, max_chunks=None):
    root = dataset_root(name)
    st = Stages(root)
    if st.done("splits"):
        return "complete"                      # finished earlier: nothing is re-read or re-written
    if path is None:                           # resume with the path recorded when the dataset was started
        sch = load_json(root / "schema.json")
        if sch is None:
            raise RuntimeError(f"{name}: no dataset path given and none recorded yet.")
        src = sch["sources"][0]
        path = sch.get("dataset_path") or (src["path"] if src["member"] or len(sch["sources"]) == 1
                                           else str(Path(src["path"]).parent))
    spec = dict(C.DATASETS[name])
    spec["path"] = str(path)
    log = get_logger(f"stage4.{name}", root / "logs" / "stage4.log")
    log.info(f"===== Stage 4: {name} =====")
    save_json(env_manifest(), C.PROJECT_ROOT / "provenance" / "env_stage4.json")

    if st.done("schema"):
        schema = load_json(root / "schema.json")
        if schema["sources"][0]["path"] != str(discover_sources(path)[0].path):
            raise RuntimeError("Dataset path differs from the one recorded in schema.json.")
        sources = discover_sources(path)
    else:
        schema, sources = build_schema(spec, root, log)
        schema["dataset_path"] = str(path)
        save_json(schema, root / "schema.json")
        st.mark("schema", {"n_columns": schema["n_columns"], "n_candidate": schema["n_candidate"]})

    if not st.done("pass1"):
        if not run_pass1(spec, root, schema, sources, log, max_chunks):
            return "interrupted"
        st.mark("pass1")
    if not st.done("dedup"):
        s = run_dedup(spec, root, schema, log)
        st.mark("dedup", {"n_working_set": s["n_working_set"]})
    if not st.done("pass2"):
        if not run_pass2(spec, root, schema, sources, log, max_chunks):
            return "interrupted"
        st.mark("pass2")
    if not st.done("assemble"):
        n = assemble(spec, root, schema, log)
        st.mark("assemble", {"rows": n})
    if not st.done("eda"):
        run_eda(spec, root, schema, log)
        st.mark("eda")
    if not st.done("splits"):
        make_splits(spec, root, schema, log)
        st.mark("splits")
    log.info(f"===== Stage 4 complete for {name} =====")
    return "complete"


DOWNSTREAM = {"schema": ["schema", "pass1", "dedup", "pass2", "assemble", "eda", "splits"],
              "dedup": ["dedup", "pass2", "assemble", "eda", "splits"]}
DIRS = {"schema": ["audit", "extract", "workset", "splits", "reports", "figures", "state"],
        "dedup": ["extract", "workset", "splits", "reports", "figures"]}


def reset_dataset(name, from_step):
    """Delete a dataset's Stage 4 outputs from `from_step` onward so they are rebuilt.
    from_step='schema' -> everything (needed when the feature roles change);
    from_step='dedup'  -> keeps the full-data pass 1 (needed when only the deduplication policy changes)."""
    root = dataset_root(name)
    if from_step not in DOWNSTREAM:
        raise ValueError("from_step must be 'schema' or 'dedup'")
    if from_step == "schema":
        if root.exists():
            shutil.rmtree(root)
        return f"{name}: all Stage 4 outputs removed"
    st = Stages(root)
    for s_ in DOWNSTREAM[from_step]:
        st.reset(s_)
    for d in DIRS[from_step]:
        if (root / d).exists():
            shutil.rmtree(root / d)
    return f"{name}: outputs from '{from_step}' onward removed; pass 1 kept"


def write_stage4_report():
    """Collect every dataset's key tables into one markdown report plus a zip to share for review."""
    lines = ["# Stage 4 report: data audit, working sets and splits", ""]
    env = load_json(C.PROJECT_ROOT / "provenance" / "env_stage4.json", {})
    lines += [f"Environment: Python {env.get('python')}, pandas {env.get('packages', {}).get('pandas')}, "
              f"scikit-learn {env.get('packages', {}).get('sklearn')}; RAM {env.get('ram_gb')} GB", ""]
    zpath = C.PROJECT_ROOT / "stage4_review_bundle.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for name in C.RUN_ORDER:
            root = dataset_root(name)
            if not (root / "state" / "splits.done").exists():
                lines += [f"## {name}", "", "_Not complete yet._", ""]
                continue
            sch = load_json(root / "schema.json")
            ds = load_json(root / "reports" / "dedup_summary.json")
            eda = load_json(root / "reports" / "eda_summary.json")
            flow = pd.read_csv(root / "reports" / "T_class_flow.csv")
            show = flow[["class", "raw_rows", "repository_reported", "removed_missing_inf",
                         "removed_exact_duplicates", "unique_rows", "ambiguous_unique_rows",
                         "working_set_rows", "working_set_ambiguous", "status"]]
            lines += [f"## {name}", "",
                      f"- Columns: {sch['n_columns']}; candidate features: {sch['n_candidate']}; "
                      f"main space B: {sch['n_space_B']}; space C (ablation): {sch['n_space_C']}",
                      f"- Raw rows: {ds['n_raw_rows']:,} (repository total stated: {ds['repository_total_reported']}; "
                      f"repository class sum: {ds['repository_class_sum']})",
                      f"- Removed: invalid rows {ds['n_bad_rows']:,} (of which empty label {ds.get('n_missing_label_rows', 0):,}); "
                      f"exact duplicates {ds['n_exact_duplicates_removed']:,}",
                      f"- Ambiguous (same vector, different labels; kept, flagged): {ds['n_ambiguous_unique_rows']:,} unique rows "
                      f"in {ds['n_ambiguous_vectors']:,} vectors; in working set {ds['n_working_set_ambiguous']:,}",
                      f"- Unique rows: {ds['n_unique_rows']:,}; working set: {ds['n_working_set']:,}",
                      f"- Excluded classes: {ds['excluded_classes']}; fragile classes: {ds['fragile_classes']}",
                      f"- Binary-label mismatches: {ds['binary_label_mismatches']}",
                      f"- Constant features: {eda['constant_features']}; near-constant: {eda['near_constant_features']}",
                      f"- Schema warnings: {sch['warnings']}", "", df_markdown(show, "{:,.0f}"), "",
                      "Top single-feature separability (macro-F1; chance = "
                      f"{eda['chance_macroF1']:.3f}):", "",
                      df_markdown(pd.DataFrame(eda["top10_single_feature"]), "{:.3f}"), ""]
            for sub in ("reports", "figures"):
                for f in sorted((root / sub).glob("*")):
                    if f.suffix in (".csv", ".json", ".png") and "spearman_matrix" not in f.name:
                        z.write(f, f"{name}/{sub}/{f.name}")
            z.write(root / "schema.json", f"{name}/schema.json")
            z.write(root / "logs" / "stage4.log", f"{name}/stage4.log")
        md = "\n".join(lines)
        z.writestr("STAGE4_REPORT.md", md)
        for p in (C.PROJECT_ROOT / "provenance").glob("*.json"):
            z.write(p, f"provenance/{p.name}")
    (C.PROJECT_ROOT / "STAGE4_REPORT.md").write_text(md, encoding="utf-8")
    return zpath

"""Stage 5 runner: fits and verifies the training-only preprocessing for every dataset, split and variant,
computes the mutual-information ranking (training rows only) and bundles the reports for review."""
import zipfile

import pandas as pd

from . import config as C
from .preprocess import VARIANTS, load_workset, mi_ranking, verify_preprocessing
from .utils import Stages, df_markdown, get_logger, load_json


def run_stage5(name):
    root = C.PROJECT_ROOT / "datasets" / name
    if not (root / "state" / "splits.done").exists():
        raise RuntimeError(f"Stage 4 is not complete for {name}.")
    st = Stages(root)
    log = get_logger(f"stage5.{name}", root / "logs" / "stage5.log")
    _, schema = load_workset(name)
    if not st.done("stage5_main"):
        verify_preprocessing(name, variants=["main"], logger=log)          # all 5 splits
        st.mark("stage5_main")
    if not st.done("stage5_variants"):
        others = [v for v in VARIANTS[schema["kind"]] if v != "main"]
        verify_preprocessing(name, seeds=[0], variants=others, logger=log,       # split 0 only (re-checked in Stage 6)
                             out_name="T_preprocessing_verification_variants.csv")
        st.mark("stage5_variants")
    if not st.done("stage5_mi"):
        mi_ranking(name, seed=0)
        st.mark("stage5_mi")
    log.info(f"[stage5] {name} complete")
    return "complete"


def write_stage5_bundle():
    z = C.PROJECT_ROOT / "stage5_review_bundle.zip"
    lines = ["# Stage 5 report: preprocessing verification", ""]
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in C.RUN_ORDER:
            root = C.PROJECT_ROOT / "datasets" / name
            rep = root / "reports"
            if not (root / "state" / "stage5_mi.done").exists():
                lines += [f"## {name}", "_not complete_", ""]
                continue
            main = pd.read_csv(rep / "T_preprocessing_verification.csv")
            var = pd.read_csv(rep / "T_preprocessing_verification_variants.csv")
            show = pd.concat([main, var])[["variant", "seed", "task", "n_classes", "n_input_cols",
                                           "n_output_features", "n_train", "n_val", "n_test", "test_ambiguous",
                                           "max_abs_train_mean_numeric", "max_abs_train_sd_minus1"]]
            fl = load_json(root / "preproc" / "main" / "s0" / "fit_log.json")
            lines += [f"## {name}", "",
                      f"- Dropped constant (split 0): {fl['dropped_constant']}",
                      f"- Dropped redundant (split 0): {fl['dropped_redundant']}",
                      f"- Encoders (split 0): {fl['encoders']}", "",
                      df_markdown(show, "{:.6f}"), ""]
            mi = pd.read_csv(rep / "T_mi_ranking_s0_main.csv").head(15)
            lines += ["Mutual-information ranking (split 0 training rows, top 15):", "",
                      df_markdown(mi[["rank", "feature", "mutual_information"]], "{:.4f}"), ""]
            for f in list(rep.glob("T_preprocessing_verification*.csv")) + list(rep.glob("T_mi_ranking*.csv")):
                zf.write(f, f"{name}/reports/{f.name}")
            for f in (root / "preproc").rglob("fit_log.json"):
                zf.write(f, f"{name}/preproc/{f.relative_to(root / 'preproc')}")
            zf.write(root / "logs" / "stage5.log", f"{name}/stage5.log")
        md = "\n".join(lines)
        zf.writestr("STAGE5_REPORT.md", md)
    (C.PROJECT_ROOT / "STAGE5_REPORT.md").write_text(md, encoding="utf-8")
    return z


def reset_stage5(name):
    """Remove Stage 5 completion markers so the dataset is re-processed (fitted files are overwritten)."""
    st = Stages(C.PROJECT_ROOT / "datasets" / name)
    for k in ("stage5_main", "stage5_variants", "stage5_mi"):
        st.reset(k)
    return f"{name}: Stage 5 will be re-run"

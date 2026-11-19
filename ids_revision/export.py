"""Move the Stage 6 inputs between Google Drive (Colab) and a local GPU machine.

On Colab:   make_local_bundle()  -> IDS_Revision/stage6_inputs.zip  (download it once, unzip locally)
Locally:    results stay under <PROJECT_ROOT>/results and hpo/; review bundles are uploaded to the chat.
Only what Stage 6 needs is exported: schema, working-set features, frozen splits, class lists.
Raw-data passes (audit/extract), meta columns and logs stay on Drive.
"""
import zipfile

from . import config as C

NEEDED = ["schema.json", "workset/features.parquet", "workset/workset_ids.parquet", "splits/*",
          "preproc/classes_*.json", "reports/*.csv", "reports/*.json"]


def make_local_bundle():
    z = C.PROJECT_ROOT / "stage6_inputs.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as zf:      # parquet/npz are already compressed
        for name in C.RUN_ORDER:
            root = C.PROJECT_ROOT / "datasets" / name
            if not (root / "state" / "splits.done").exists():
                raise RuntimeError(f"{name}: Stage 4 not complete")
            for pat in NEEDED:
                for f in root.glob(pat):
                    zf.write(f, f"datasets/{name}/{f.relative_to(root)}")
            for f in (root / "state").glob("*.done"):
                zf.write(f, f"datasets/{name}/state/{f.name}")
        for f in (C.PROJECT_ROOT / "provenance").glob("*.json"):
            zf.write(f, f"provenance/{f.name}")
        zf.write(C.PROJECT_ROOT / "ids_revision_stage4.zip", "ids_revision_stage4.zip")
    return z, round(z.stat().st_size / 1e9, 2)

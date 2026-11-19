# Leakage-aware evaluation of multiclass IoT intrusion detection

Code, configuration and results for the manuscript

> **A leakage-aware comparative study of deep neural networks and tree ensembles for imbalanced multiclass intrusion detection in IoT networks using CICIoT2023 and NetFlow-v3 datasets**
> Mustapha Ismail Kwari, N. Rajkumar, C. Selvarathi, Rabiu Aliyu Abdulkadir and Muhammad Salahudeen Mansur. Submitted to *Scientific Reports* (2026).

Archived release v1.0.0: https://doi.org/10.5281/zenodo.24379372 (all versions: [![DOI](https://zenodo.org/badge/1464560970.svg)](https://doi.org/10.5281/zenodo.24379371))

The repository contains the complete pipeline that produced every number, table and figure in the manuscript
(1,024 runs, final audit PASS), the saved result tables, and a script that redraws the manuscript figures from
those tables. The raw datasets are not redistributed; they are obtained from their official sources (see *Data*).

---

## What the pipeline does

| Step | What happens | Manuscript |
|---|---|---|
| Data audit | Every raw file is checksummed (SHA-256) and validated; counts are measured, not taken from documentation | §3.1, Table 2 |
| Deduplication | Exact duplicates on (feature vector, label) are removed **before** splitting; vectors that occur under several labels are flagged as ambiguous | §3.2 |
| Working sets and splits | Class-capped working sets (≤ 200,000 flows per class for NetFlow-v3, ≤ 50,000 for CICIoT2023); five stratified 64/16/20 splits (seeds 0–4), frozen and checksummed | §3.2 |
| Preprocessing | Identifier and timestamp fields excluded; every learned step fitted on the training partition only, with a hash check that validation and test data never alter the fitted state | §3.3 |
| Models | LR, DT, RF, XGBoost, LightGBM, MLP-S, MLP-S-wide, MLP-D; Optuna TPE tuning on split 0, then frozen | §3.4, Table 3 |
| Imbalance handling | None, class weights, focal loss, ROS, SMOTE, Borderline-SMOTE, SMOTENC; training rows only; synthetic-to-test nearest-neighbour check | §3.5 |
| Factorial ablation | 2 × 2 × 2 × 2 design: depth (matched parameters) × batch normalisation × dropout × SMOTE | §3.6 |
| Controls | Label-shuffle control; naive protocol without deduplication, decomposed by copy status | §3.7, §4.1 |
| Statistics | Corrected resampled *t*-test (Nadeau–Bengio), Holm correction, exact McNemar, stratified bootstrap | §3.7, §4.7 |
| Transfer, efficiency | Binary cross-dataset transfer among NetFlow-v3 datasets; size, latency, throughput, memory, training time on a fixed CPU | §3.8, §4.8–4.9 |
| Audit | Every reported metric recomputed from saved predictions; splits, configurations and class counts re-verified | §3.9 |

## Repository layout

```
ids_revision/            Python package (version 0.11.2, the exact code used for all reported results)
notebooks/
  reproduce_colab.ipynb  Runs the full study on Google Colab, stage by stage, resumable
tools/
  make_figures.py        Redraws manuscript Figs 1-10 and Supplementary Figs S1-S2 from results/
  export_from_drive.py   Exports split identifiers and per-run files from a finished project folder
results/
  tables/                Result tables behind every manuscript table (CSV)
  summary_runs.csv       One row per run (1,024 runs): configuration and all overall metrics
  stage9/                Statistical tests, bootstrap intervals, factorial effects, transfer, efficiency
  audit/                 Final audit report and the individual checks
  figures_pipeline/      Per-model figures written by the pipeline (inputs to make_figures.py)
figures/                 Manuscript figures (PNG, 300 dpi, and PDF), created by tools/make_figures.py
provenance/              Raw-file checksums; software and hardware of the runs
splits/                  Split checksums and working-set row identifiers (see splits/README.md)
```

## Data

| Dataset | Source | Files used | Raw flows |
|---|---|---|---|
| CICIoT2023 | Canadian Institute for Cybersecurity, <https://www.unb.ca/cic/datasets/iotdataset-2023.html> | 63 merged CSV files (`Merged01.csv` … `Merged63.csv`) | 45,019,243 |
| NF-BoT-IoT-v3 | University of Queensland NIDS datasets, <https://staff.itee.uq.edu.au/marius/NIDS_datasets/> | `NF-BoT-IoT-v3.zip` | 16,933,808 |
| NF-ToN-IoT-v3 | same | `NF-ToN-IoT-v3.zip` | 27,520,260 |
| NF-UNSW-NB15-v3 | same | `NF-UNSW-NB15-v3.zip` | 2,365,424 |

The SHA-256 checksum and size of every raw file are in `provenance/raw_checksums.json`. The pipeline computes
them on first read and stops if a file differs from a previously recorded checksum.

## Quick start: redraw the figures from the saved results (no datasets needed)

```bash
git clone https://github.com/kwari4real-code/leakage-aware-iot-ids.git
cd leakage-aware-iot-ids
pip install -r requirements.txt
python tools/make_figures.py            # writes figures/
```

## Full reproduction

Open `notebooks/reproduce_colab.ipynb` in Google Colab, set the repository URL and the output folder in the
**Setup** cell, give the dataset locations in the Stage 4 cell, and run the stages in order. Each cell resumes
where it stopped. GPU cells (MLPs, XGBoost) were run on an NVIDIA T4; CPU cells on a two-core Colab runtime
(Intel Xeon 2.20 GHz, 12.7 GB RAM). The full study needs several days of runtime spread over many sessions.

Outputs are written under the chosen folder: `datasets/<name>/` (audit, working set, frozen splits,
preprocessors), `results/<dataset>/<task>/<variant>/<model>__<imbalance>/s<seed>/` (one folder per run, with
`config.json`, `metrics.json`, `per_class.csv`, `confusion.csv`, `preds.npz` and, for MLPs, `history.csv`),
`hpo/`, `reports_stage9/` and `paper/` (tables and figures).

## Where each manuscript item comes from

| Manuscript | File in `results/` |
|---|---|
| Table 2 | `tables/Table_datasets.csv`; Fig. 2 data: `tables/Table_class_partitions.csv` |
| Table 3, Supplementary Table S1 | `tables/Table_hpo.csv` |
| Table 4, Fig. 3 | `tables/Table_naive_vs_dedup.csv`, `tables/Table_naive_decomposition.csv` |
| §4.1 label-shuffle control | `tables/Table_label_shuffle.csv` |
| Table 5, Fig. 4 | `tables/Table_baselines_full_test.csv` (unambiguous test flows: `Table_baselines_unambiguous_test.csv`) |
| Table 6, Fig. 6 | `tables/Table_shortcut_ablation.csv` |
| Table 7, Fig. 7 | `tables/Table_imbalance_strategies.csv` |
| Table 8 | `tables/Table_bootstrap_ci_split0.csv`; all classes: `stage9/T9_bootstrap_ci.csv` |
| Table 9, Fig. 8 | `tables/Table_factorial_effects.csv`; all responses: `stage9/T9_factorial_effects.csv` |
| Table 10 | `tables/Table_feature_selection.csv` |
| Table 11 | `tables/Table_statistical_tests.csv`; all 114 comparisons: `stage9/T9_tests.csv` |
| Table 12, Fig. 9 | `tables/Table_transfer.csv`; per run: `stage9/T9_transfer_runs.csv` |
| Table 13, Fig. 10 | `tables/Table_efficiency.csv`, `tables/Table_training_time.csv`, `stage9/efficiency_cpu.csv` |
| Supplementary Table S2 | `tables/Table_natural_distribution.csv` |
| Supplementary Tables S3–S4 | `tables/Table_per_class_lgbm.csv`, `tables/Table_per_class_mlp_d.csv` |
| Supplementary Table S5 | `tables/Table_synthetic_overlap_split0.csv` |
| Supplementary Table S6 | `tables/Table_factorial_configurations.csv` |
| Every run | `summary_runs.csv` |
| §3.9 audit | `audit/AUDIT_REPORT.md`, `audit/audit_checks.csv` |

## Code map

| Module | Role |
|---|---|
| `config.py` | Seeds, caps, split fractions, feature roles of each schema, expected counts from the documentation |
| `sources.py`, `audit.py`, `dedup.py`, `extract.py`, `eda.py`, `splits.py`, `taxonomy.py` | Stage 4: reading, checksums, validation, deduplication, working sets, frozen splits |
| `preprocess.py`, `stage5.py` | Stage 5: training-only preprocessing and feature variants |
| `models.py`, `hpo.py`, `runner.py`, `metrics.py`, `stage6.py`, `naive.py` | Stage 6: models, tuning, the run harness, metrics, baselines and controls |
| `imbalance.py`, `stage7.py` | Stage 7: imbalance-handling strategies |
| `stage8.py` | Stage 8: factorial ablation and feature selection |
| `stats9.py`, `transfer.py`, `efficiency.py` | Stage 9: statistics, transfer, efficiency |
| `posthoc.py`, `report.py`, `report89.py` | Post-hoc analyses, tables and pipeline figures |
| `qa.py` | Final audit |
| `repair.py` | Detection and verified repair of run folders when a cloud-storage write fails |
| `pipeline.py`, `master.py`, `utils.py`, `export.py` | Orchestration and helpers |

Module docstrings retain the internal stage numbering and design-log dates of the study; the code is
unchanged from the version that produced the reported results.

## Reproducibility notes

- **Seeds.** Working-set sampling seed 2026; split seeds 0–4; per-split model initialisation seeds; Optuna
  sampler seed 0. Every run's `config.json` records its seeds, library versions and device.
- **Determinism.** Data audit, deduplication, working sets, splits and preprocessing are deterministic and
  checksummed. GPU training of neural networks is not bit-for-bit reproducible across hardware, so variation
  over the five splits is reported for every result.
- **Lost prediction files.** For 16 LightGBM runs of the imbalance comparison, the per-flow prediction files were
  lost to a storage fault after the metrics had been written. Their confusion matrices reproduce the saved
  metrics exactly and were used for all order-free analyses; these runs are excluded from the McNemar tests
  and are marked `PREDS_LOST.txt` in their run folders (manuscript §3.9).
- **Software.** Python 3.13; package versions in `requirements.txt` and `provenance/environment_final_cpu.json`.
  PyTorch 2.14 is not pinned in `requirements.txt`; install the build that matches your CUDA version
  (Google Colab ships one).

## Citation

If you use this code, please cite the article and the archived release (`CITATION.cff`).

## Licence

Code: MIT (see `LICENSE`). The result tables and figures in `results/` and `figures/` are released under
CC BY 4.0. The datasets remain under the terms of their original publishers.

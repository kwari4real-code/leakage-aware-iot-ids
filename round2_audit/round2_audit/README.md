# Deep Neural Networks and Tree Ensembles for Imbalanced Multiclass IoT Intrusion Detection Under Data Leakage Safeguards
 Round-2 revision analyses (Scientific Reports, second revision)

These files answer Reviewer in the second round of review. No model was retrained: every number was computed
from the frozen splits and the saved outputs of the existing runs.

| File | Purpose | Manuscript |
|---|---|---|
| `round2_overlap_audit.py` | Counts the test flows of splits 1–4 that were used for hyperparameter tuning on split 0, and re-scores the model comparison and the factorial ablation on test flows never used for tuning (Google Colab, reads the project folder on Google Drive) | Sections 3.4, 3.7, 4.7; Table 11; Supplementary Tables S11–S13 |
| `round2_novel_subset.py` | Share of test flows whose input vector occurs in training under any label, and model comparisons on novel test flows (reads the released `runs` folders) | Sections 3.2, 4.7; Supplementary Table S10 |
| `reports_round2/R2_overlap_counts.csv` | Overlap counts per dataset and split | Supplementary Table S11 |
| `reports_round2/R2_restricted_runs.csv` | Macro-F1 of every run on the full and the restricted test sets | Supplementary Tables S12–S13 |
| `reports_round2/R2_model_tests.csv` | Model comparisons, full and restricted test sets | Table 11; Supplementary Table S12 |
| `reports_round2/R2_factorial_effects.csv` | Factorial effects, full and restricted test sets | Supplementary Table S13 |
| `reports_round2/shared_vectors.csv`, `novel_means.csv`, `novel_model_tests.csv` | Output of `round2_novel_subset.py` | Supplementary Table S10 |

On the full test sets, `round2_overlap_audit.py` reproduces Table 11 and all factorial effects of Table 9 exactly.

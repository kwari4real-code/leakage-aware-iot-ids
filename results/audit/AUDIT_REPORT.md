# Final audit – PASS

Generated 2026-11-14T07:20:40Z UTC

| # | check | status | detail |
|---|---|---|---|
| 1 | Stages 4-5 complete; no failed runs | PASS | incomplete: none; failed runs: none; quarantined, not yet retrained: none; completed runs: 1024 |
| 2 | Frozen splits: checksums, disjoint, complete | PASS | 40 splits verified (8 datasets) |
| 3 | Class-count arithmetic | PASS | all identities hold |
| 4 | Run configs match frozen data | PASS | 1024 runs checked |
| 5 | Metrics recomputed from saved predictions | PASS | max |difference| = 0.00e+00; 16 runs with lost predictions checked from their confusion matrices |
| 6 | Saved labels match working-set labels | PASS | all test labels and indices match |
| 7 | Label-shuffle runs at chance level | PASS | CICIoT2023 0.018 (1/K=0.029); NF-BoT-IoT-v3 0.195 (1/K=0.200); NF-ToN-IoT-v3 0.102 (1/K=0.100); NF-UNSW-NB15-v3 0.080 (1/K=0.100) |
| 8 | Summary table agrees with run files | PASS | 1024 rows verified |
| 9 | Provenance records present | PASS | env_stage4.json, raw_checksums.json |

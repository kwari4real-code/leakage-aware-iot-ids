# Per-run files

`runs.zip` (written by `tools/export_from_drive.py`) contains one folder per run, mirroring the layout
`<dataset>/<task>/<variant>/<model>__<imbalance>/s<seed>/`, with the small text files each run wrote:
`config.json` (parameters, seeds, library versions, device, data checksums), `metrics.json` (overall metrics on
the full, unambiguous and novel test flows), `per_class.csv`, `confusion.csv` and, for MLPs, `history.csv`.
Per-flow predictions and trained models are not included.

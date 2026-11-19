# Frozen splits

Each dataset was divided into training, validation and test partitions (64 / 16 / 20 %) by stratified random
sampling with seeds 0–4, after exact deduplication and class capping. The partitions were frozen and checksummed
before any model was trained; `ids_revision.splits.load_split` refuses a split whose SHA-256 does not match.

After running `tools/export_from_drive.py` on the finished project folder, this directory holds, for each
dataset folder used in the study:

- `<dataset>/manifest.json` — SHA-256 of the train, validation and test index arrays of every split;
- `<dataset>/workset_row_ids.csv.gz` — `row_id,label` of every working-set flow, sorted by `row_id`.

`row_id = (file index << 40) + row number`, where the file index is the position of the raw file in the sorted
list of the dataset's files and the row number is 0-based within that file. Together with
`provenance/raw_checksums.json`, every flow can be traced to one line of one raw file.

The split index files themselves (`split_s0.npz` … `split_s4.npz`) are larger and are not stored in this
repository; they can be deposited as a separate Zenodo record, and they can also be regenerated: the pipeline rebuilds the working sets and
splits deterministically from the raw files (working-set seed 2026, split seeds 0–4) and verifies them against
`manifest.json`.

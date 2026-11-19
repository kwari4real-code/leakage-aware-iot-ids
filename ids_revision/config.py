"""Central configuration for the IDS revision study (Stage 4: data audit and working sets).

All values here were approved in the Stage 3 design. Dataset PATHS are set in the
notebook (cell 2) so that this file never needs editing on Colab.

Provenance of the `expected_counts` below: class counts reported on the official
UQ repository page (https://staff.itee.uq.edu.au/marius/NIDS_datasets/), accessed
2026-10-31. They are used ONLY to compare against the counts measured from your
files; the measured counts are what the study reports.
"""
from pathlib import Path

# ----------------------------------------------------------------- locations
PROJECT_ROOT = Path("/content/drive/MyDrive/IDS_Revision")   # all outputs (persistent)
LOCAL_CACHE = Path("/content/raw_cache")                     # fast local copy of raw files (lost on disconnect; re-copied automatically)
LOCAL_SCRATCH = None        # set to a local-disk Path on Colab (e.g. /content/scratch); None = use PROJECT_ROOT directly
STAGE_TO_LOCAL = True                                        # copy raw files from Drive to local disk before reading (faster, and gives SHA-256 checksums)

# ----------------------------------------------------------------- processing
CHUNK_ROWS = 500_000            # rows per chunk; must not change once a dataset has started (enforced)
HASH_KEYS = ("idsrev-hashkey-A", "idsrev-hashkey-B")   # two 16-char keys -> 128-bit row fingerprints

# ----------------------------------------------------------------- reproducibility
WORKSET_SEED = 2026             # seed for per-class capping
SPLIT_SEEDS = (0, 1, 2, 3, 4)   # five repeated stratified partitions
TEST_FRAC = 0.20                # 20 % test
VAL_FRAC = 0.20                 # 20 % of the remaining 80 % -> 16 % validation, 64 % train

# ----------------------------------------------------------------- class-size rules
MIN_CLASS_ROWS_HARD = 10        # classes below this after deduplication are excluded from the multiclass task (reported, never silent)
MIN_CLASS_ROWS_WARN = 100       # classes below this are flagged as statistically fragile

# ----------------------------------------------------------------- EDA
EDA_SAMPLE_PER_CLASS = 5_000    # stratified sample per class for the single-feature screen
CORR_SAMPLE = 100_000           # rows for Spearman correlation
SCREEN_TREE_DEPTH = 6           # depth of single-feature decision tree in the shortcut screen
FIG_DPI = 300

# ----------------------------------------------------------------- NetFlow v3 schema roles
NF_META = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS"]
NF_PORTS = ["L4_SRC_PORT", "L4_DST_PORT"]
# v0.5 (approved revision of the Stage 4 policy):
#  - L4_SRC_PORT is an ephemeral, OS-assigned connection identifier. Kept in the working set for the 4-way
#    port ablation, but excluded from the main feature space B, so it can no longer make otherwise identical
#    flows look unique (Stage 4 v0.4 showed 28-68 % of NetFlow test rows had exact twins once ports were removed).
#  - DNS_QUERY_ID is a random transaction identifier.
NF_ID_LIKE = ["DNS_QUERY_ID", "L4_SRC_PORT"]
# Byte-rate columns undefined at zero flow duration (NaN = 0/0, inf = x/0). In v0.4 they caused the removal of
# 5 % (UNSW) and 6 % (BoT-IoT) of rows, concentrated in Benign, Generic, Reconnaissance and Theft. They are
# deterministic functions of IN/OUT_BYTES and FLOW_DURATION_MILLISECONDS (both retained), so they are excluded
# as inputs and stored with the meta columns for diagnostics only.
NF_DERIVED_UNDEFINED = ["SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES"]
NF_CATEGORICAL = ["PROTOCOL", "L7_PROTO", "ICMP_TYPE", "ICMP_IPV4_TYPE", "DNS_QUERY_TYPE",
                  "FTP_COMMAND_RET_CODE", "TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS"]


def _nf(name, cap, expected, total_reported):
    return dict(
        name=name, kind="netflow",
        label_col="Attack", binary_col="Label",
        meta_cols=list(NF_META) + list(NF_DERIVED_UNDEFINED),   # never inputs; stored separately for diagnostics
        id_like_cols=list(NF_ID_LIKE),           # in the working set, excluded from the main feature space B
        ablation_drop_cols=["L4_DST_PORT"],      # space C = B minus destination port
        categorical_cols=list(NF_CATEGORICAL),
        cap=cap, expected_counts=expected, expected_total_reported=total_reported,
        path=None,
    )


DATASETS = {
    "NF-UNSW-NB15-v3": _nf("NF-UNSW-NB15-v3", 200_000, {
        "Benign": 2_237_731, "Fuzzers": 33_816, "Analysis": 2_381, "Backdoor": 1_226, "DoS": 5_980,
        "Exploits": 42_748, "Generic": 19_651, "Reconnaissance": 17_074, "Shellcode": 4_659, "Worms": 158},
        2_365_424),
    "NF-BoT-IoT-v3": _nf("NF-BoT-IoT-v3", 200_000, {
        "Benign": 51_989, "Reconnaissance": 1_695_132, "DDoS": 7_150_882, "DoS": 8_034_190, "Theft": 1_651},
        16_993_808),   # NB: the repository's stated total does not equal the sum of its class counts (16,933,844)
    "NF-ToN-IoT-v3": _nf("NF-ToN-IoT-v3", 200_000, {
        "Benign": 16_792_214, "Backdoor": 203_384, "DoS": 203_456, "DDoS": 4_141_256, "Injection": 381_777,
        "MITM": 6_013, "Password": 1_594_777, "Ransomware": 3_971, "Scanning": 1_358_977, "XSS": 2_834_435},
        27_520_260),
    "CICIoT2023": dict(
        name="CICIoT2023", kind="ciciot",
        label_col="label", binary_col=None,
        meta_cols=[], id_like_cols=[],
        ablation_drop_cols=["IAT", "Number", "Weight"],   # suspected capture artefacts (hypothesis tested in EDA)
        categorical_cols=[],
        cap=50_000, expected_counts=None, expected_total_reported=None,
        path=None,
    ),
}

# Recommended processing order: smallest first, so problems surface quickly.
RUN_ORDER = ["NF-UNSW-NB15-v3", "NF-BoT-IoT-v3", "NF-ToN-IoT-v3", "CICIoT2023"]

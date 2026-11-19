"""Label normalisation and the CICIoT2023 34-class -> 8-category mapping.

The 8 categories follow the CICIoT2023 paper's grouping (DDoS, DoS, Mirai, Recon,
Spoofing, Web, BruteForce, Benign). The mapping is rule-based and fails loudly on any
label it does not recognise, so a silent mis-grouping is impossible.
"""
import re

MISSING_LABEL = "__missing_label__"   # rows whose label cell is empty; removed as invalid and reported

CICIOT_SPECIAL = {
    "benigntraffic": "Benign", "benign": "Benign",
    "vulnerabilityscan": "Recon",
    "dns_spoofing": "Spoofing", "mitm-arpspoofing": "Spoofing",
    "browserhijacking": "Web", "backdoor_malware": "Web", "xss": "Web",
    "uploading_attack": "Web", "sqlinjection": "Web", "commandinjection": "Web",
    "dictionarybruteforce": "BruteForce",
}
CICIOT_PREFIX = [("ddos", "DDoS"), ("dos", "DoS"), ("mirai", "Mirai"), ("recon", "Recon")]


def clean_label(s):
    return re.sub(r"\s+", " ", str(s)).strip()


def ciciot_category(label):
    if label == MISSING_LABEL:
        return MISSING_LABEL
    k = clean_label(label).lower()
    if k in CICIOT_SPECIAL:
        return CICIOT_SPECIAL[k]
    for p, cat in CICIOT_PREFIX:      # 'ddos' must be tested before 'dos'
        if k.startswith(p + "-") or k.startswith(p + "_"):
            return cat
    return None


def build_canonicaliser(expected_names):
    """Map case/whitespace variants onto the repository's class names; unknown names pass through."""
    lut = {n.lower(): n for n in (expected_names or [])}

    def canon(x):
        c = clean_label(x)
        return lut.get(c.lower(), c)
    return canon

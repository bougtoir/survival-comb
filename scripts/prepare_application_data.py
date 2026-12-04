"""Extract the NCCTG lung cancer data (application, Section 5) from the
persisted CRAN source snapshot of the R package survival.

Input : data/raw/survival_3.2-13.tar.gz  (original snapshot, never edited)
Output: data/derived/ncctg_lung.csv      (all 228 rows, all 10 columns)

The SHA-256 of the raw snapshot is checked against data/raw/PROVENANCE.json
before extraction, so a re-downloaded or altered archive is refused.
"""
import hashlib
import io
import json
import os
import tarfile
import tempfile

import pyreadr

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "derived", "ncctg_lung.csv")
MEMBER = "survival/data/cancer.rda"


def sha256(path):
    """Return the hex SHA-256 digest of the file at `path`."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    with open(os.path.join(RAW, "PROVENANCE.json"), encoding="utf-8") as f:
        prov = json.load(f)["sources"][0]
    tar_path = os.path.join(RAW, prov["file"])
    if sha256(tar_path) != prov["sha256"]:
        raise SystemExit(f"checksum mismatch for {tar_path}")
    with tarfile.open(tar_path, "r:gz") as tar:
        payload = tar.extractfile(MEMBER).read()
    with tempfile.TemporaryDirectory() as tmp:
        rda = os.path.join(tmp, "cancer.rda")
        with open(rda, "wb") as f:
            f.write(payload)
        lung = pyreadr.read_r(rda)["lung"]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    buf = io.StringIO()
    lung.to_csv(buf, index=False, lineterminator="\n")
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        f.write(buf.getvalue())
    print(f"wrote {OUT}: {lung.shape[0]} rows, sha256 {sha256(OUT)}")


if __name__ == "__main__":
    main()

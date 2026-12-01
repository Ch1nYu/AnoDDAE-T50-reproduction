"""Check every file listed in MANIFEST.csv against its recorded size and sha256.

Usage (from this folder):  python verify_manifest.py
MANIFEST.csv columns: rel_path, source_path, size, sha256 (size/sha256 computed on lab, read-only).
Also reports local files under this folder's copied data that are not in the manifest.
Standard library only. Exit code 1 on any mismatch or missing file.
"""
import csv
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OWN = {"MANIFEST.csv", "SUMMARY.md", "HANDOFF.md", "summarize.py", "verify_manifest.py",
       "paired_stage4.py", "paired_stage4_datasets.csv", "paired_stage4_mean57.csv", "paired_stage4_stats.csv"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    listed = set()
    bad = 0
    with open(os.path.join(HERE, "MANIFEST.csv"), newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        rel = r["rel_path"]
        listed.add(rel)
        p = os.path.join(HERE, *rel.split("/"))
        if not os.path.exists(p):
            print("MISSING", rel)
            bad += 1
        elif os.path.getsize(p) != int(r["size"]) or sha256(p) != r["sha256"]:
            print("MISMATCH", rel)
            bad += 1
    extra = []
    for root, _, files in os.walk(HERE):
        for f in files:
            rel = os.path.relpath(os.path.join(root, f), HERE).replace(os.sep, "/")
            if rel not in listed and rel not in OWN and not rel.startswith("__pycache__"):
                extra.append(rel)
    for e in extra:
        print("NOT_IN_MANIFEST", e)
    print(f"{len(rows)} files in manifest, {bad} missing or mismatched, {len(extra)} unlisted")
    sys.exit(1 if bad or extra else 0)


if __name__ == "__main__":
    main()

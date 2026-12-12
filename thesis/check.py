"""Verify archived inputs without unpickling or training anything."""

import argparse
from collections import Counter
import csv
import hashlib
from pathlib import Path

from thesis import paths

MANIFEST = paths.ROOT / "docs" / "inputs.tsv"


def verify(groups):
    with MANIFEST.open(encoding="utf-8") as file:
        entries = list(csv.DictReader(file, delimiter="\t"))
    known = {row["group"] for row in entries}
    unknown = set(groups) - known - {"all"}
    if unknown:
        raise ValueError(f"Unknown input group {sorted(unknown)}. Choose from {sorted(known)} or all.")
    selected = known if "all" in groups else set(groups) | {"core"}
    counts = Counter()
    failures = []
    for row in entries:
        if row["group"] not in selected:
            continue
        file = Path(paths.read(row["path"]))
        if not file.is_file():
            failures.append(f"Missing {file}")
            continue
        with file.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != row["sha256"]:
            failures.append(f"Different content at {file}")
        else:
            counts[row["group"]] += 1
    return counts, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="*", help="Input groups from docs/inputs.tsv or all. Default: core")
    try:
        counts, failures = verify(parser.parse_args().groups)
    except ValueError as exc:
        parser.error(str(exc))
    for group, n in sorted(counts.items()):
        print(f"{group}: verified {n} files")
    for failure in failures:
        print(failure)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

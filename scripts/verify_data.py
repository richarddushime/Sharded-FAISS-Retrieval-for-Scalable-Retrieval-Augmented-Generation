"""verify_data.py — check corpora on disk against docs/data_manifest.json.

data/ is not committed: the corpora are large and reconstructible from
scripts/ingest_beir.py. What *is* committed is their checksums, so a reviewer
who rebuilds the inputs can confirm they got the same bytes the results were
measured on — the difference between "I ran the same commands" and "I ran on
the same data".

    python scripts/verify_data.py                  # check whatever is present
    python scripts/verify_data.py --dataset scifact
    python scripts/verify_data.py --strict         # missing files are failures

Exit status is non-zero if any present file mismatches, so this is safe to
chain ahead of a benchmark run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "docs" / "data_manifest.json"


def sha256_of(path: Path) -> str:
    """Streamed so a 170k-document corpus does not have to fit in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", help="check only this dataset key from the manifest")
    ap.add_argument("--strict", action="store_true",
                    help="treat an absent file as a failure rather than a skip")
    args = ap.parse_args()

    manifest = json.loads(MANIFEST.read_text())
    datasets = manifest["datasets"]
    if args.dataset:
        if args.dataset not in datasets:
            print(f"unknown dataset {args.dataset!r}; known: {', '.join(datasets)}", file=sys.stderr)
            return 2
        datasets = {args.dataset: datasets[args.dataset]}

    checked = mismatched = missing = 0

    for name, spec in datasets.items():
        print(f"\n{name}")
        print(f"  rebuild: {spec['produced_by']}")
        for rel, expected in spec["files"].items():
            path = REPO_ROOT / rel
            if not path.exists():
                missing += 1
                print(f"  [ -- ] {rel}  (absent)")
                continue

            actual = sha256_of(path)
            size = path.stat().st_size
            if actual == expected["sha256"] and size == expected["bytes"]:
                checked += 1
                print(f"  [ ok ] {rel}  {expected['lines']:,} lines")
            else:
                mismatched += 1
                print(f"  [FAIL] {rel}")
                print(f"           expected sha256 {expected['sha256']}  ({expected['bytes']:,} bytes)")
                print(f"           actual   sha256 {actual}  ({size:,} bytes)")

    print(f"\n{checked} verified, {mismatched} mismatched, {missing} absent")
    if mismatched:
        print("\nA mismatch usually means a different BEIR release, a different "
              "--max-docs/--seed, or a partial download. Re-run the rebuild "
              "command shown above.", file=sys.stderr)
        return 1
    if missing and args.strict:
        print("\n--strict: absent files count as failures.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

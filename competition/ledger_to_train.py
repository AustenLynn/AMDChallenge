"""Build Train.csv for a generation workspace from its ledgers (for runs the kit's finalize refuses).

The kit's finalize.py requires every worker shard to complete. When a worker stops early (e.g. the
generator's own "No indoor native route ... after fixed candidate budget" error for one episode), the
accepted episodes in the ledgers are still valid. This tool writes Train.csv from ledger rows only after
checking each row's input NPZ exists and matches its recorded SHA-256, and that annotations exist.
It also writes a JSON provenance note listing per-cell counts and any expected-but-missing coverage.

  python -m competition.ledger_to_train --generated data/extra004/generated --expected-per-worker 1728 1512 1944
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import sys
from pathlib import Path

from competition.evaluate import TARGETS


class LedgerError(ValueError):
    pass


def build(generated: Path, expected_per_worker: list[int] | None = None) -> dict:
    rows, seen = [], set()
    per_worker = {}
    for path in sorted(generated.glob("generation_worker*.jsonl")):
        w = int(path.stem.replace("generation_worker", ""))
        n = 0
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r["ID"] in seen:
                raise LedgerError(f"duplicate ID {r['ID']} in {path.name}")
            seen.add(r["ID"])
            npz = generated / "inputs" / f"{r['ID']}.npz"
            if not npz.is_file():
                raise LedgerError(f"missing inputs/{r['ID']}.npz")
            if hashlib.sha256(npz.read_bytes()).hexdigest() != r["input_sha256"]:
                raise LedgerError(f"SHA-256 mismatch for inputs/{r['ID']}.npz")
            if not (generated / "annotations" / f"{r['ID']}.npz").is_file():
                raise LedgerError(f"missing annotations/{r['ID']}.npz")
            if len(r["targets"]) != len(TARGETS):
                raise LedgerError(f"{r['ID']}: {len(r['targets'])} targets")
            rows.append(r)
            n += 1
        per_worker[w] = n
    if not rows:
        raise LedgerError(f"no ledger rows in {generated}")
    rows.sort(key=lambda r: r["ID"])
    with open(generated / "Train.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(("ID", "sequence_path") + TARGETS)
        for r in rows:
            wr.writerow([r["ID"], f"inputs/{r['ID']}.npz"] + [repr(float(v)) for v in r["targets"]])
    cells = collections.Counter(r["cell"] for r in rows)
    note = {"rows": len(rows), "per_worker": per_worker, "cells": dict(sorted(cells.items())),
            "families": dict(sorted(collections.Counter(c.split("/")[2] for c in [r["cell"] for r in rows]).items())),
            "scenes": dict(sorted(collections.Counter(r["cell"].split("/")[0] for r in rows).items()))}
    if expected_per_worker:
        note["expected_per_worker"] = dict(enumerate(expected_per_worker))
        note["missing_per_worker"] = {w: e - per_worker.get(w, 0) for w, e in enumerate(expected_per_worker)}
        note["complete"] = all(v == 0 for v in note["missing_per_worker"].values())
    (generated / "ledger_train_provenance.json").write_text(json.dumps(note, indent=2))
    return note


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generated", required=True, type=Path)
    ap.add_argument("--expected-per-worker", type=int, nargs="*")
    args = ap.parse_args(argv)
    try:
        note = build(args.generated, args.expected_per_worker)
    except (LedgerError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({k: v for k, v in note.items() if k != "cells"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

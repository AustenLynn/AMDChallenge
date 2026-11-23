"""Combine generated batches into one dataset view, with metadata derived from generation ledgers.

Creates <output>/inputs and <output>/annotations as per-file symlinks into the source batches (no
copies), a combined Train.csv whose sequence paths are relative to <output>, and metadata.csv with
ID, scene, avatar, family and source taken from each batch's own generation_worker*.jsonl ledgers.
Refuses duplicate IDs across batches and any ID whose ledger row or files are missing.

  python -m competition.combine --sources data/reference/generated data/extra001/generated \
      --output data/combined
  python -m competition.folds --train data/combined/Train.csv --metadata data/combined/metadata.csv \
      --output data/combined/folds.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

from competition.evaluate import TARGETS, EvaluationError, read_labels


class CombineError(ValueError):
    pass


def ledger_metadata(source: Path) -> dict[str, dict]:
    meta = {}
    ledgers = sorted(source.glob("generation_worker*.jsonl"))
    if not ledgers:
        raise CombineError(f"{source}: no generation_worker*.jsonl ledgers")
    for path in ledgers:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            scene, avatar, family = row["cell"].split("/")
            if row["ID"] in meta:
                raise CombineError(f"{source}: ID {row['ID']} appears twice in ledgers")
            meta[row["ID"]] = {"scene": scene, "avatar": avatar, "family": family}
    return meta


def combine(sources: list[Path], output: Path) -> dict:
    rows, meta, origin = {}, {}, {}
    for src in sources:
        src = src.resolve()
        try:
            labels = read_labels(src / "Train.csv")
        except EvaluationError as exc:
            raise CombineError(str(exc)) from None
        led = ledger_metadata(src)
        missing = sorted(set(labels) - set(led))
        if missing:
            raise CombineError(f"{src}: {len(missing)} Train.csv IDs have no ledger row (e.g. {missing[:3]})")
        for i, y in labels.items():
            if i in rows:
                raise CombineError(f"duplicate ID {i} in {origin[i]} and {src}")
            for kind in ("inputs", "annotations"):
                if not (src / kind / f"{i}.npz").is_file():
                    raise CombineError(f"{src}: missing {kind}/{i}.npz")
            rows[i], meta[i], origin[i] = y, led[i], src
    for kind in ("inputs", "annotations"):
        (output / kind).mkdir(parents=True, exist_ok=True)
    for i, src in origin.items():
        for kind in ("inputs", "annotations"):
            link = output / kind / f"{i}.npz"
            target = src / kind / f"{i}.npz"
            if link.is_symlink() or link.exists():
                if link.resolve() != target:
                    raise CombineError(f"{link} already points elsewhere")
                continue
            os.symlink(target, link)
    ids = sorted(rows)
    with open(output / "Train.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(("ID", "sequence_path") + TARGETS)
        for i in ids:
            w.writerow([i, f"inputs/{i}.npz"] + [repr(v) for v in rows[i]])
    with open(output / "metadata.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(("ID", "scene", "avatar", "family", "source"))
        for i in ids:
            w.writerow([i, meta[i]["scene"], meta[i]["avatar"], meta[i]["family"], str(origin[i])])
    counts = {str(s.resolve()): sum(1 for o in origin.values() if o == s.resolve()) for s in sources}
    return {"rows": len(ids), "by_source": counts}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", required=True, nargs="+", type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args(argv)
    try:
        print(json.dumps(combine(args.sources, args.output), indent=2))
    except (CombineError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

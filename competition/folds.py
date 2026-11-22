"""Deterministic training-only fold assignment, balanced within scene/avatar/family groups."""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import sys
from pathlib import Path

from competition.evaluate import EvaluationError, read_labels

GROUP_KEYS = ("scene", "avatar", "family")


class FoldError(ValueError):
    pass


def _digest(*parts) -> int:
    payload = json.dumps(list(parts), separators=(",", ":"), ensure_ascii=True)
    return int.from_bytes(hashlib.sha256(payload.encode()).digest(), "big")


def _read_metadata(path: Path) -> dict[str, tuple[str, ...]]:
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        need = ("ID",) + GROUP_KEYS
        missing = [k for k in need if k not in (reader.fieldnames or [])]
        if missing:
            raise FoldError(f"metadata {path} missing columns {missing}")
        out: dict[str, tuple[str, ...]] = {}
        for lineno, row in enumerate(reader, start=2):
            rid = (row["ID"] or "").strip()
            if not rid:
                raise FoldError(f"metadata line {lineno}: empty ID")
            if rid in out:
                raise FoldError(f"metadata line {lineno}: duplicate ID {rid}")
            out[rid] = tuple(row[k] for k in GROUP_KEYS)
    return out


def assign_folds(train_path: Path, metadata_path: Path, seed: int = 41, n_folds: int = 3) -> dict[str, int]:
    if n_folds < 2:
        raise FoldError("n_folds must be at least 2")
    try:
        labels = read_labels(Path(train_path))
    except EvaluationError as exc:
        raise FoldError(str(exc)) from None
    meta = _read_metadata(Path(metadata_path))
    if labels.keys() != meta.keys():
        a, b = sorted(labels.keys() - meta.keys()), sorted(meta.keys() - labels.keys())
        raise FoldError(f"ID mismatch: {len(a)} train-only (e.g. {a[:3]}), {len(b)} metadata-only (e.g. {b[:3]})")
    groups: dict[tuple[str, ...], list[str]] = collections.defaultdict(list)
    for rid, g in meta.items():
        groups[g].append(rid)
    small = {g: len(ids) for g, ids in groups.items() if len(ids) < n_folds}
    if small:
        raise FoldError(
            f"{len(small)} scene/avatar/family groups have fewer than {n_folds} episodes "
            f"(e.g. {next(iter(small.items()))}); the sample is too small for this validation scheme"
        )
    folds: dict[str, int] = {}
    for g in sorted(groups):
        ids = sorted(groups[g], key=lambda i: (_digest(seed, list(g), i), i))
        offset = _digest(seed, list(g), "offset") % n_folds
        for k, rid in enumerate(ids):
            folds[rid] = (offset + k) % n_folds
    return folds


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", required=True, type=Path)
    ap.add_argument("--metadata", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--folds", type=int, default=3)
    args = ap.parse_args(argv)
    try:
        folds = assign_folds(args.train, args.metadata, args.seed, args.folds)
    except (FoldError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ID", "fold"])
        for rid in sorted(folds):
            w.writerow([rid, folds[rid]])
    counts = collections.Counter(folds.values())
    print(json.dumps({"ids": len(folds), "seed": args.seed, "fold_counts": {str(k): counts[k] for k in sorted(counts)}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

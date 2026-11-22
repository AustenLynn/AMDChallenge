"""Exact leaderboard metric: 1 - mean of nine per-target RMSEs."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

TARGETS: tuple[str, ...] = (
    "risk_forward_1s", "risk_forward_2s", "risk_forward_3s",
    "risk_slow_1s", "risk_slow_2s", "risk_slow_3s",
    "risk_stop_1s", "risk_stop_2s", "risk_stop_3s",
)


class EvaluationError(ValueError):
    pass


def _read_rows(path: Path, kind: str) -> dict[str, tuple[float, ...]]:
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        if "ID" not in fields:
            raise EvaluationError(f"{kind} file {path} has no ID column")
        missing = [t for t in TARGETS if t not in fields]
        if missing:
            raise EvaluationError(f"{kind} file {path} is missing target columns: {missing}")
        rows: dict[str, tuple[float, ...]] = {}
        for lineno, row in enumerate(reader, start=2):
            rid = (row.get("ID") or "").strip()
            if not rid:
                raise EvaluationError(f"{kind} line {lineno}: empty ID")
            if rid in rows:
                raise EvaluationError(f"{kind} line {lineno}: duplicate ID {rid}")
            values = []
            for t in TARGETS:
                raw = row.get(t)
                try:
                    v = float(raw)
                except (TypeError, ValueError):
                    raise EvaluationError(f"{kind} line {lineno}: {t}={raw!r} is not a number") from None
                if not math.isfinite(v):
                    raise EvaluationError(f"{kind} line {lineno}: {t}={raw!r} is not finite")
                if not 0.0 <= v <= 1.0:
                    raise EvaluationError(f"{kind} line {lineno}: {t}={v} outside [0, 1]")
                values.append(v)
            rows[rid] = tuple(values)
    if not rows:
        raise EvaluationError(f"{kind} file {path} has no rows")
    return rows


def read_labels(path: Path) -> dict[str, tuple[float, ...]]:
    return _read_rows(Path(path), "labels")


def score_csv(labels_path: Path, predictions_path: Path) -> dict:
    labels = read_labels(labels_path)
    preds = _read_rows(Path(predictions_path), "predictions")
    missing = sorted(labels.keys() - preds.keys())
    extra = sorted(preds.keys() - labels.keys())
    if missing or extra:
        raise EvaluationError(
            f"ID mismatch: {len(missing)} missing from predictions (e.g. {missing[:3]}), "
            f"{len(extra)} unexpected (e.g. {extra[:3]})"
        )
    n = len(labels)
    rmse = {}
    for j, t in enumerate(TARGETS):
        sse = math.fsum((preds[i][j] - labels[i][j]) ** 2 for i in labels)
        rmse[t] = math.sqrt(sse / n)
    mean_rmse = math.fsum(rmse.values()) / len(TARGETS)
    return {"rows": n, "rmse_by_target": rmse, "mean_rmse": mean_rmse, "score": 1.0 - mean_rmse}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", required=True, type=Path)
    ap.add_argument("--predictions", required=True, type=Path)
    args = ap.parse_args(argv)
    try:
        result = score_csv(args.labels, args.predictions)
    except (EvaluationError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    json.dump(result, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())

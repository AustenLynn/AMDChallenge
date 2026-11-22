"""Out-of-fold evaluation of the supplied ExtraTrees baseline on the reference folds.

Reuses the kit's feature extraction and model settings (starter_baseline.features / make_model)
unchanged; only the validation scheme differs: episode-level folds from competition.folds instead
of one random 80/20 split. Every row is predicted by a model that never saw it. Scores use the
exact leaderboard metric from competition.evaluate.

Run with the Python 3.12 baseline environment (numpy, pandas, scikit-learn, joblib):

  python -m competition.cv_baseline --train <workspace>/generated/Train.csv \
      --folds artifacts/reference_folds.csv --metadata TrainMetadata.csv \
      --kit Phase1TrainGenerator --output outputs/cv_baseline
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from competition.evaluate import TARGETS, EvaluationError, read_labels, score_csv


class CVError(ValueError):
    pass


def load_kit_baseline(kit: Path):
    path = Path(kit) / "starter_baseline.py"
    if not path.is_file():
        raise CVError(f"{path} not found; pass --kit pointing at the Phase1TrainGenerator folder")
    spec = importlib.util.spec_from_file_location("starter_baseline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if tuple(module.TARGETS) != TARGETS:
        raise CVError("kit TARGETS differ from competition.evaluate.TARGETS")
    return module, hashlib.sha256(path.read_bytes()).hexdigest()


def read_table(train_csv: Path) -> tuple[list[str], list[str], np.ndarray]:
    """IDs, sequence paths and targets, in file order, validated by the exact scorer's reader."""
    try:
        labels = read_labels(train_csv)
    except EvaluationError as exc:
        raise CVError(str(exc)) from None
    with open(train_csv, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if "sequence_path" not in rows[0]:
        raise CVError(f"{train_csv} has no sequence_path column")
    ids = [r["ID"].strip() for r in rows]
    return ids, [r["sequence_path"] for r in rows], np.array([labels[i] for i in ids], dtype=np.float64)


def read_folds(path: Path) -> dict[str, int]:
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    folds = {r["ID"]: int(r["fold"]) for r in rows}
    if len(folds) != len(rows):
        raise CVError(f"{path} has duplicate IDs")
    return folds


def align_folds(ids: list[str], folds: dict[str, int], allow_subset: bool) -> np.ndarray:
    unknown = [i for i in ids if i not in folds]
    if unknown:
        raise CVError(f"{len(unknown)} training IDs are not in the fold manifest (e.g. {unknown[:3]}); "
                      "independently generated episodes need their own fold assignment")
    missing = set(folds) - set(ids)
    if missing and not allow_subset:
        raise CVError(f"{len(missing)} manifest IDs are absent from Train.csv; pass --allow-subset "
                      "for a partial generation run")
    arr = np.array([folds[i] for i in ids])
    present = sorted(set(arr.tolist()))
    if present != sorted(set(folds.values())):
        raise CVError(f"only folds {present} have rows; cannot cross-validate")
    return arr


def build_features(ids, paths, root: Path, feature_fn, cache: Path | None, key: str) -> np.ndarray:
    if cache and cache.is_file():
        with np.load(cache, allow_pickle=False) as z:
            if str(z["key"]) == key and z["ids"].tolist() == list(ids):
                print(f"Features: loaded cache {cache}", flush=True)
                return z["X"]
    X = []
    for n, p in enumerate(paths, 1):
        X.append(feature_fn(Path(root) / p))
        if n % 200 == 0:
            print(f"Features: {n} / {len(paths)}", flush=True)
    X = np.stack(X)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, X=X, ids=np.array(ids), key=np.array(key))
    return X


def per_target_rmse(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean((p - y) ** 2, axis=0))


def cross_validate(X: np.ndarray, y: np.ndarray, fold: np.ndarray, make_model):
    """Returns (oof_model, oof_constant, per_fold). The constant is the training-fold target mean."""
    oof = np.full_like(y, np.nan)
    const = np.full_like(y, np.nan)
    per_fold = {}
    for k in sorted(set(fold.tolist())):
        tr, va = fold != k, fold == k
        model = make_model().fit(X[tr], y[tr])
        oof[va] = model.predict(X[va])
        const[va] = y[tr].mean(axis=0)
        m, c = per_target_rmse(y[va], oof[va]).mean(), per_target_rmse(y[va], const[va]).mean()
        per_fold[str(k)] = {"rows": int(va.sum()), "score_model": 1 - float(m), "score_constant": 1 - float(c)}
        print(f"Fold {k}: rows={int(va.sum())} model={1 - m:.4f} constant={1 - c:.4f}", flush=True)
    assert np.isfinite(oof).all() and np.isfinite(const).all()
    return oof, const, per_fold


def group_diagnostics(ids, y, preds: dict[str, np.ndarray], metadata: Path) -> dict:
    with open(metadata, newline="") as fh:
        meta = {r["ID"]: r for r in csv.DictReader(fh)}
    missing = [i for i in ids if i not in meta]
    if missing:
        raise CVError(f"{len(missing)} training IDs missing from metadata (e.g. {missing[:3]}); "
                      "reference metadata only matches the reference recipe")
    out = {}
    for key in ("family", "scene", "avatar"):
        labels = np.array([meta[i][key] for i in ids])
        out[key] = {g: {"rows": int((labels == g).sum()),
                        **{f"mean_rmse_{name}": float(per_target_rmse(y[labels == g], p[labels == g]).mean())
                           for name, p in preds.items()}}
                    for g in sorted(set(labels.tolist()))}
    return out


def write_predictions(path: Path, ids, pred: np.ndarray) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(("ID",) + TARGETS)
        for i, row in zip(ids, pred):
            w.writerow([i] + [repr(float(v)) for v in row])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True, type=Path, help="generated Train.csv (sequence paths relative to it)")
    ap.add_argument("--folds", required=True, type=Path)
    ap.add_argument("--kit", required=True, type=Path, help="Phase1TrainGenerator folder")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--metadata", type=Path, help="metadata for family/scene/avatar diagnostics")
    ap.add_argument("--allow-subset", action="store_true", help="accept a partial generation run")
    args = ap.parse_args(argv)
    try:
        kit, kit_sha = load_kit_baseline(args.kit)
        ids, paths, y = read_table(args.train)
        fold = align_folds(ids, read_folds(args.folds), args.allow_subset)
        args.output.mkdir(parents=True, exist_ok=True)
        X = build_features(ids, paths, args.train.parent, kit.features, args.output / "features_cache.npz", kit_sha)
        oof, const, per_fold = cross_validate(X, y, fold, kit.make_model)
        write_predictions(args.output / "oof_extratrees.csv", ids, oof)
        write_predictions(args.output / "oof_constant.csv", ids, const)
        metrics = {
            "rows": len(ids), "features": int(X.shape[1]), "kit_starter_baseline_sha256": kit_sha,
            "folds_file": str(args.folds), "subset": len(ids) != len(read_folds(args.folds)),
            "extratrees": score_csv(args.train, args.output / "oof_extratrees.csv"),
            "constant": score_csv(args.train, args.output / "oof_constant.csv"),
            "per_fold": per_fold,
        }
        if args.metadata:
            metrics["groups"] = group_diagnostics(ids, y, {"extratrees": oof, "constant": const}, args.metadata)
    except (CVError, EvaluationError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: metrics[k]["score"] for k in ("extratrees", "constant")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

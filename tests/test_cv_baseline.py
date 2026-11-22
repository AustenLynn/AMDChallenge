"""Tests for competition.cv_baseline. Need numpy/scikit-learn (baseline env); skipped otherwise."""
import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HAVE_DEPS = all(importlib.util.find_spec(m) for m in ("numpy", "sklearn", "pandas", "joblib"))
ROOT = Path(__file__).resolve().parent.parent
KIT = ROOT / "Phase1TrainGenerator"

if HAVE_DEPS:
    import numpy as np
    from competition import cv_baseline as cv
    from competition.evaluate import TARGETS


class RecordingModel:
    """Predicts the mean of its training targets and records which rows it saw."""
    seen = []

    def fit(self, X, y):
        RecordingModel.seen.append(set(X[:, 0].astype(int).tolist()))
        self.mu = y.mean(0)
        return self

    def predict(self, X):
        return np.tile(self.mu, (len(X), 1))


@unittest.skipUnless(HAVE_DEPS, "numpy/scikit-learn not installed")
class CrossValidateTests(unittest.TestCase):
    def test_out_of_fold_and_constant(self):
        rng = np.random.default_rng(0)
        n = 30
        X = np.column_stack([np.arange(n), rng.random(n)])
        y = rng.integers(0, 65, (n, 9)) / 64
        fold = np.arange(n) % 3
        RecordingModel.seen = []
        oof, const, per_fold = cv.cross_validate(X, y, fold, RecordingModel)
        for k, seen in enumerate(RecordingModel.seen):
            self.assertFalse(seen & set(np.flatnonzero(fold == k).tolist()), "model saw its validation rows")
        for k in range(3):
            np.testing.assert_allclose(const[fold == k], np.tile(y[fold != k].mean(0), ((fold == k).sum(), 1)))
        np.testing.assert_allclose(oof, const)
        self.assertEqual(sum(v["rows"] for v in per_fold.values()), n)

    def test_align_folds(self):
        folds = {"a": 0, "b": 1, "c": 2, "d": 0}
        np.testing.assert_array_equal(cv.align_folds(["c", "a", "b", "d"], folds, False), [2, 0, 1, 0])
        with self.assertRaisesRegex(cv.CVError, "not in the fold manifest"):
            cv.align_folds(["a", "b", "c", "zzz"], folds, True)
        with self.assertRaisesRegex(cv.CVError, "allow-subset"):
            cv.align_folds(["a", "b", "c"], folds, False)
        np.testing.assert_array_equal(cv.align_folds(["a", "b", "c"], folds, True), [0, 1, 2])
        with self.assertRaisesRegex(cv.CVError, "only folds"):
            cv.align_folds(["a", "d"], folds, True)


@unittest.skipUnless(HAVE_DEPS and (KIT / "starter_baseline.py").is_file(), "deps or kit missing")
class EndToEndTests(unittest.TestCase):
    """Runs the real kit features and ExtraTrees on tiny synthetic episodes."""

    def test_cli(self):
        rng = np.random.default_rng(1)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "inputs").mkdir()
            ids = [f"ep{i:02d}" for i in range(9)]
            for i in ids:
                np.savez(d / "inputs" / f"{i}.npz",
                         rgb=rng.integers(0, 256, (9, 192, 256, 3), dtype=np.uint8),
                         depth=rng.random((9, 192, 256), dtype=np.float32) * 8,
                         camera_to_episode=np.tile(np.eye(4, dtype=np.float32), (9, 1, 1)),
                         telemetry=rng.random((9, 9), dtype=np.float32),
                         angular_velocity=rng.random(9, dtype=np.float32))
            with open(d / "Train.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(("ID", "sequence_path") + TARGETS)
                for i in ids:
                    w.writerow([i, f"inputs/{i}.npz"] + (rng.integers(0, 65, 9) / 64).tolist())
            with open(d / "folds.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(("ID", "fold"))
                for n, i in enumerate(ids):
                    w.writerow([i, n % 3])
            out = d / "out"
            args = ["--train", str(d / "Train.csv"), "--folds", str(d / "folds.csv"), "--kit", str(KIT), "--output", str(out)]
            self.assertEqual(cv.main(args), 0)
            m = json.loads((out / "metrics.json").read_text())
            self.assertEqual(m["rows"], 9)
            self.assertEqual(set(m["per_fold"]), {"0", "1", "2"})
            self.assertTrue(0 <= m["extratrees"]["score"] <= 1)
            # second run uses the feature cache; results match up to threaded float summation order
            self.assertEqual(cv.main(args), 0)
            again = json.loads((out / "metrics.json").read_text())["extratrees"]
            self.assertAlmostEqual(again["score"], m["extratrees"]["score"], places=12)
            for t in TARGETS:
                self.assertAlmostEqual(again["rmse_by_target"][t], m["extratrees"]["rmse_by_target"][t], places=12)


if __name__ == "__main__":
    unittest.main()

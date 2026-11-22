import csv
import math
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from competition.evaluate import TARGETS, EvaluationError, score_csv

ROOT = Path(__file__).resolve().parent.parent


def write(path, rows, columns=("ID",) + TARGETS):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(columns)
        for r in rows:
            w.writerow(r)
    return path


class EvaluateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        rng = random.Random(0)
        self.labels = [[f"id{i}"] + [rng.randint(0, 64) / 64 for _ in TARGETS] for i in range(6)]
        self.lpath = write(self.d / "labels.csv", self.labels)

    def tearDown(self):
        self.tmp.cleanup()

    def test_perfect(self):
        p = write(self.d / "p.csv", self.labels)
        r = score_csv(self.lpath, p)
        self.assertEqual(r["rows"], 6)
        self.assertEqual(r["mean_rmse"], 0.0)
        self.assertEqual(r["score"], 1.0)

    def test_unequal_errors_not_pooled(self):
        lab = write(self.d / "l1.csv", [["a"] + [0.0] * 9])
        pred = write(self.d / "p1.csv", [["a"] + [0, 0, 1, 0, 0, 0, 0, 0, 0]])
        r = score_csv(lab, pred)
        self.assertAlmostEqual(r["mean_rmse"], 1 / 9)
        self.assertAlmostEqual(r["score"], 8 / 9)
        # pooled RMSE would be 1/3
        self.assertNotAlmostEqual(r["mean_rmse"], 1 / 3)
        self.assertEqual(r["rmse_by_target"]["risk_forward_3s"], 1.0)

    def test_labels_with_sequence_path(self):
        cols = ("ID", "sequence_path") + TARGETS
        lab = write(self.d / "l2.csv", [[r[0], "x.npz"] + r[1:] for r in self.labels], cols)
        p = write(self.d / "p.csv", self.labels)
        self.assertEqual(score_csv(lab, p)["score"], 1.0)

    def test_shuffled_ids(self):
        rows = list(self.labels)
        random.Random(3).shuffle(rows)
        p = write(self.d / "p.csv", rows)
        self.assertEqual(score_csv(self.lpath, p)["score"], 1.0)

    def test_id_mismatches(self):
        for name, rows in {
            "missing": self.labels[:-1],
            "extra": self.labels + [["zzz"] + [0.0] * 9],
            "duplicate": self.labels + [self.labels[0]],
            "empty_id": self.labels + [[""] + [0.0] * 9],
        }.items():
            with self.subTest(name):
                with self.assertRaises(EvaluationError):
                    score_csv(self.lpath, write(self.d / f"{name}.csv", rows))

    def test_empty(self):
        with self.assertRaises(EvaluationError):
            score_csv(self.lpath, write(self.d / "e.csv", []))

    def test_missing_column(self):
        cols = ("ID",) + TARGETS[:-1]
        p = write(self.d / "m.csv", [r[:-1] for r in self.labels], cols)
        with self.assertRaisesRegex(EvaluationError, "risk_stop_3s"):
            score_csv(self.lpath, p)

    def test_bad_values(self):
        for bad in ("nan", "inf", "-inf", "-0.01", "1.01", "abc", ""):
            with self.subTest(bad):
                rows = [list(r) for r in self.labels]
                rows[2][4] = bad
                with self.assertRaises(EvaluationError):
                    score_csv(self.lpath, write(self.d / "b.csv", rows))

    def test_nonmonotone_scored_as_submitted(self):
        lab = write(self.d / "l3.csv", [["a"] + [0.0] * 9])
        pred = write(self.d / "p3.csv", [["a", 0.5, 0.2, 0.1] + [0.0] * 6])
        r = score_csv(lab, pred)
        self.assertAlmostEqual(r["rmse_by_target"]["risk_forward_1s"], 0.5)
        self.assertAlmostEqual(r["rmse_by_target"]["risk_forward_2s"], 0.2)
        self.assertAlmostEqual(r["mean_rmse"], 0.8 / 9)

    def test_cli(self):
        lab = write(self.d / "l1.csv", [["a"] + [0.0] * 9])
        pred = write(self.d / "p1.csv", [["a"] + [0, 0, 1, 0, 0, 0, 0, 0, 0]])
        ok = subprocess.run([sys.executable, "-m", "competition.evaluate", "--labels", str(lab), "--predictions", str(pred)],
                            cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn('"score": 0.888', ok.stdout)
        bad = subprocess.run([sys.executable, "-m", "competition.evaluate", "--labels", str(lab), "--predictions", str(self.lpath)],
                             cwd=ROOT, capture_output=True, text=True)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("error:", bad.stderr)


if __name__ == "__main__":
    unittest.main()

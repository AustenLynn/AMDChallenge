import collections
import csv
import random
import tempfile
import unittest
from pathlib import Path

from competition.evaluate import TARGETS
from competition.folds import FoldError, assign_folds


def make(d, n_per_group=(5, 7, 3, 4), shuffle_seed=None, meta_rows=None, train_rows=None):
    meta = meta_rows
    if meta is None:
        meta = []
        for g, n in enumerate(n_per_group):
            for k in range(n):
                meta.append([f"g{g}_{k}", f"s{g % 2}", f"a{g}", "crossing_left"])
    train = train_rows if train_rows is not None else [[m[0], "x.npz"] + [0.0] * 9 for m in meta]
    if shuffle_seed is not None:
        meta, train = list(meta), list(train)
        random.Random(shuffle_seed).shuffle(meta)
        random.Random(shuffle_seed + 1).shuffle(train)
    tp, mp = Path(d) / f"train{shuffle_seed}.csv", Path(d) / f"meta{shuffle_seed}.csv"
    with open(tp, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(("ID", "sequence_path") + TARGETS); w.writerows(train)
    with open(mp, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(("ID", "scene", "avatar", "family", "prefix_behavior", "annotation_path"))
        w.writerows([m + ["go", "a.npz"] for m in meta])
    return tp, mp, meta


class FoldTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_deterministic_under_shuffle(self):
        a = assign_folds(*make(self.d, shuffle_seed=None)[:2])
        b = assign_folds(*make(self.d, shuffle_seed=7)[:2])
        self.assertEqual(a, b)
        c = assign_folds(*make(self.d)[:2], seed=42)
        self.assertNotEqual(a, c)

    def test_coverage_and_balance(self):
        tp, mp, meta = make(self.d)
        folds = assign_folds(tp, mp)
        self.assertEqual(set(folds), {m[0] for m in meta})
        self.assertTrue(set(folds.values()) <= {0, 1, 2})
        groups = collections.defaultdict(list)
        for m in meta:
            groups[tuple(m[1:4])].append(folds[m[0]])
        for g, fs in groups.items():
            c = collections.Counter(fs)
            counts = [c.get(k, 0) for k in range(3)]
            self.assertLessEqual(max(counts) - min(counts), 1, g)

    def test_duplicate_ids_rejected(self):
        tp, mp, meta = make(self.d)
        _, mp2, _ = make(self.d, meta_rows=meta + [meta[0]], shuffle_seed=99)
        with self.assertRaises(FoldError):
            assign_folds(tp, mp2)

    def test_mismatched_ids_rejected(self):
        tp, mp, meta = make(self.d)
        tp2, _, _ = make(self.d, meta_rows=meta, train_rows=[[m[0], "x"] + [0.0] * 9 for m in meta[1:]], shuffle_seed=5)
        with self.assertRaisesRegex(FoldError, "mismatch"):
            assign_folds(tp2, mp)

    def test_small_group_rejected(self):
        tp, mp, _ = make(self.d, n_per_group=(5, 2))
        with self.assertRaisesRegex(FoldError, "too small"):
            assign_folds(tp, mp)


if __name__ == "__main__":
    unittest.main()

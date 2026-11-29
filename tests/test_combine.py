import csv
import json
import tempfile
import unittest
from pathlib import Path

from competition.combine import CombineError, combine
from competition.evaluate import TARGETS


def make_batch(root: Path, ids, cells=None, skip_ledger=(), skip_file=()):
    root.mkdir(parents=True)
    for kind in ("inputs", "annotations"):
        (root / kind).mkdir()
    with open(root / "Train.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(("ID", "sequence_path") + TARGETS)
        for i in ids:
            w.writerow([i, f"inputs/{i}.npz"] + [0.5] * 9)
    with open(root / "generation_worker0.jsonl", "w") as fh:
        for n, i in enumerate(ids):
            if i not in skip_ledger:
                cell = (cells or {}).get(i, f"small/male_0/{'passing' if n % 2 else 'merging'}")
                fh.write(json.dumps({"ID": i, "cell": cell}) + "\n")
    for i in ids:
        for kind in ("inputs", "annotations"):
            if (kind, i) not in skip_file:
                (root / kind / f"{i}.npz").write_bytes(b"x")
    return root


class CombineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_combines_with_symlinks_and_ledger_metadata(self):
        a = make_batch(self.d / "a", ["a1", "a2"])
        b = make_batch(self.d / "b", ["b1"], cells={"b1": "large/female_2/weaving_merge"})
        out = self.d / "out"
        r = combine([a, b], out)
        self.assertEqual(r["rows"], 3)
        self.assertTrue((out / "inputs" / "b1.npz").is_symlink())
        self.assertEqual((out / "inputs" / "b1.npz").resolve(), (b / "inputs" / "b1.npz").resolve())
        meta = {m["ID"]: m for m in csv.DictReader(open(out / "metadata.csv"))}
        self.assertEqual((meta["b1"]["scene"], meta["b1"]["avatar"], meta["b1"]["family"]), ("large", "female_2", "weaving_merge"))
        rows = list(csv.DictReader(open(out / "Train.csv")))
        self.assertEqual([x["sequence_path"] for x in rows], ["inputs/a1.npz", "inputs/a2.npz", "inputs/b1.npz"])
        # idempotent re-run
        self.assertEqual(combine([a, b], out)["rows"], 3)

    def test_rejects_duplicates_missing_ledger_and_files(self):
        a = make_batch(self.d / "a", ["x1", "x2"])
        b = make_batch(self.d / "b", ["x2"])
        with self.assertRaisesRegex(CombineError, "duplicate ID x2"):
            combine([a, b], self.d / "o1")
        c = make_batch(self.d / "c", ["c1", "c2"], skip_ledger={"c2"})
        with self.assertRaisesRegex(CombineError, "no ledger row"):
            combine([c], self.d / "o2")
        e = make_batch(self.d / "e", ["e1"], skip_file={("annotations", "e1")})
        with self.assertRaisesRegex(CombineError, "missing annotations"):
            combine([e], self.d / "o3")


class LoadProbTests(unittest.TestCase):
    def test_inline_and_sidecar(self):
        try:
            import numpy as np
            from competition.human_detector_cv import load_prob
        except ImportError:
            self.skipTest("numpy/sklearn not installed")
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            arr = np.arange(24, dtype=np.float16).reshape(2, 3, 4)
            np.savez(d / "inline.npz", prob=arr)
            np.save(d / "oof_prob.npy", arr)
            np.savez(d / "side.npz", prob_file=np.array("oof_prob.npy"))
            for name in ("inline.npz", "side.npz"):
                z = np.load(d / name)
                np.testing.assert_array_equal(np.asarray(load_prob(d / name, z)), arr)
            self.assertIsInstance(load_prob(d / "side.npz", np.load(d / "side.npz")), np.memmap)


if __name__ == "__main__":
    unittest.main()

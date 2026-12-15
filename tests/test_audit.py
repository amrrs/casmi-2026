import csv
import tempfile
import unittest
from pathlib import Path

from audit import rr, read, cluster_interval, summary

example = Path("examples/paired.csv")


class Tests(unittest.TestCase):
    def test_metric(self):
        self.assertEqual(rr("X", ["D", "X", "X"]), .5)
        self.assertEqual(rr("X", []), 0)
        self.assertEqual(rr("X", ["D"] * 24 + ["X"]), .04)
        with self.assertRaises(ValueError):
            rr("X", ["X"] * 26)

    def test_example(self):
        rows = read(example)
        stats = summary(rows)
        self.assertEqual(stats["n"], 8)
        self.assertEqual((stats["better"], stats["worse"]), (3, 2))
        self.assertEqual((stats["top1 gained"], stats["top1 lost"]), (2, 1))
        self.assertEqual((stats["recovered"], stats["evicted"]), (2, 0))
        self.assertAlmostEqual(stats["delta"], 17/96)
        self.assertEqual(cluster_interval(rows, 50), cluster_interval(rows, 50))
        self.assertIsNone(cluster_interval(rows[:2]))

    def test_leaks(self):
        for before, after in (("a2,", "a1,"), ("0,D,", "2,D,")):
            with tempfile.TemporaryDirectory() as directory:
                f = Path(directory) / "bad.csv"
                f.write_text(example.read_text().replace(before, after))
                with self.assertRaises(ValueError):
                    read(f)

    def test_ledger(self):
        with open("evidence/submissions.csv") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len({r["submission"] for r in rows}), 38)
        self.assertEqual({r["variant"] for r in rows if r["private"] == "0.405"}, {"V23", "V24"})
        self.assertEqual(max(float(r["private"]) for r in rows), .405)

"""Recompute the reported validation metrics directly from the saved epochs."""

import csv
import unittest
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parents[1] / "results"
MEANS = {
    "L1-rewind": 2.1417,
    "L1-keep": 2.0533,
    "Taylor-rewind": 2.1201,
    "Taylor-keep": 2.0367,
}
SEEDS = ("42", "43", "44")


def records(filename):
    with (RESULTS / filename).open(newline="") as stream:
        return list(csv.DictReader(stream))


class RecordedResults(unittest.TestCase):
    def test_validation_means(self):
        epochs = defaultdict(list)
        for row in records("epochs.csv"):
            epochs[row["parent"], row["method"], row["stage"]].append(row)
        counts = {"R1": 10, "R2": 10, "final": 90}
        self.assertEqual(set(epochs), set(product(SEEDS, MEANS, counts)))
        for (_, _, stage), rows in epochs.items():
            rows.sort(key=lambda r: int(r["epoch"]))
            self.assertEqual(
                [int(r["epoch"]) for r in rows], list(range(1, counts[stage] + 1))
            )
        summary = records("summary.csv")
        self.assertCountEqual(
            [(r["parent"], r["method"]) for r in summary], product(SEEDS, MEANS)
        )
        metrics = defaultdict(list)
        dense = defaultdict(set)
        for row in summary:
            seed, method = row["parent"], row["method"]
            final = epochs[seed, method, "final"]
            best = min(final, key=lambda r: float(r["valid_bpc"]))
            self.assertEqual(int(row["best_epoch"]), int(best["epoch"]))
            self.assertAlmostEqual(float(row["best_bpc"]), float(best["valid_bpc"]))
            self.assertAlmostEqual(
                float(row["accuracy_at_best"]), float(best["valid_accuracy"])
            )
            self.assertAlmostEqual(
                float(row["epoch90_bpc"]), float(final[-1]["valid_bpc"])
            )
            metrics[method].append(float(best["valid_bpc"]))
            dense[seed].add(float(row["dense_best"]))
        self.assertTrue(all(len(x) == 1 for x in dense.values()))
        self.assertEqual(round(mean(next(iter(x)) for x in dense.values()), 4), 2.0981)
        self.assertEqual({k: round(mean(v), 4) for k, v in metrics.items()}, MEANS)

    def test_taylor_overlap(self):
        rows = [
            r
            for r in records("overlap.csv")
            if {r["first"], r["second"]} == {"Taylor-keep", "Taylor-rewind"}
        ]
        self.assertCountEqual(
            [(r["parent"], r["stage"]) for r in rows],
            product(SEEDS, ("R1", "R2", "final")),
        )
        final = []
        for r in rows:
            ratio = int(r["shared"]) / int(r["parameters"])
            self.assertAlmostEqual(ratio, float(r["fraction_of_kept"]))
            if r["stage"] == "R1":
                self.assertEqual(ratio, 1.0)
            if r["stage"] == "final":
                self.assertEqual(int(r["parameters"]), 932369)
                final.append(ratio)
        self.assertEqual(round(mean(final) * 100, 1), 24.7)

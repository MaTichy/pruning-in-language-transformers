"""Synthetic checks of selection, parameter ancestry and causal inference."""

import copy
import unittest

import torch

from src.model import GELUModel, Shape
from src.packing import compose, extract
from src.ranking import gated, gates, magnitude, select, taylor


class PruningTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        cfg = Shape(
            width=32,
            layers=2,
            heads=2,
            coord=8,
            scale_width=8,
            ff=64,
            vocab=12,
            context=10,
        )
        self.initial = GELUModel(cfg).eval().double()
        self.x, self.y = torch.randint(0, cfg.vocab, (2, 3, 10))
        self.y[0, -2:] = -100

    def test_study_sizes(self):
        # Count parameter shapes only, with no dense weight allocation.
        sizes = (
            (512, 1024, 64, 12672065),
            (354, 695, 32, 5188919),
            (244, 472, 16, 2174009),
            (168, 320, 8, 932369),
        )
        with torch.device("meta"):
            for width, ff, coord, count in sizes:
                net = GELUModel(Shape(width=width, ff=ff, coord=coord))
                self.assertEqual(sum(p.numel() for p in net.parameters()), count)

    def test_causality(self):
        x = self.x.clone()
        x[:, 6:] = (x[:, 6:] + 1) % self.initial.cfg.vocab
        torch.testing.assert_close(self.initial(x)[:, :6], self.initial(self.x)[:, :6])

    def test_calibration_batching(self):
        net = self.initial
        full = taylor(net, [(self.x, self.y)])
        parts = taylor(net, zip(self.x.split(1), self.y.split(1), strict=True))
        for key in full:
            torch.testing.assert_close(full[key], parts[key], rtol=1e-9, atol=1e-9)
        self.assertTrue(all(p.grad is None for p in net.parameters()))

    def test_three_cuts(self):
        x = self.x
        for rule in ("L1", "Taylor"):
            for rewind in (True, False):
                with self.subTest(rule=rule, rewind=rewind):
                    net = copy.deepcopy(self.initial)
                    parent_ids = None
                    for sizes in ((24, 42, 6), (16, 28, 4), (10, 16, 2)):
                        # Make retained and initial values distinguishable without training.
                        with torch.no_grad():
                            for p in net.parameters():
                                p.add_(0.05 * torch.randn_like(p))
                        scores = (
                            magnitude(net)
                            if rule == "L1"
                            else taylor(net, [(x, self.y)])
                        )
                        local = select(scores, sizes)
                        parent_ids = compose(parent_ids, local)
                        small = extract(net, local)
                        for mask, ref in [(None, net), (local, small)]:
                            logits = gated(net, x, gates(net, len(x), mask))
                            torch.testing.assert_close(
                                logits, ref(x), rtol=1e-9, atol=1e-9
                            )
                        reset = extract(self.initial, parent_ids)
                        expected = gated(
                            self.initial, x, gates(self.initial, len(x), parent_ids)
                        )
                        torch.testing.assert_close(
                            reset(x), expected, rtol=1e-9, atol=1e-9
                        )
                        self.assertFalse(torch.equal(small(x), reset(x)))
                        net = reset if rewind else small
                        self.assertEqual(net.cfg.scale_width, 8)
                        self.assertTrue(
                            torch.equal(
                                net.position,
                                self.initial.position[:, parent_ids["width"]],
                            )
                        )

    def test_bad_selections(self):
        net = self.initial
        scores = magnitude(net)
        for dims in ((17, 32, 4), (16, 65, 4), (16, 32, 0)):
            with self.assertRaises(ValueError):
                select(scores, dims)
        mask = select(scores, (16, 32, 4))
        mask["width"][-1] = mask["width"][0]
        with self.assertRaises(ValueError):
            extract(net, mask)
        with self.assertRaises(ValueError):
            taylor(net, [(self.x, torch.full_like(self.y, -100))])

    def test_compose_checks_local_indices_before_lookup(self):
        parent = select(magnitude(self.initial), (16, 32, 4))
        child = select(magnitude(extract(self.initial, parent)), (8, 16, 2))
        for part in ("width", "ff", "qk", "vo"):
            for invalid in (-1, 999, False, 0.0):
                with self.subTest(part=part, invalid=invalid):
                    bad = copy.deepcopy(child)
                    block = bad["blocks"][-1]
                    if part == "width":
                        bad["width"] = [invalid]
                    elif part == "ff":
                        block["ff"] = [invalid]
                    else:
                        block[part][-1] = [invalid]
                    with self.assertRaises(ValueError):
                        compose(parent, bad)

    def test_compose_rejects_repeated_or_unordered_rows(self):
        mask = select(magnitude(self.initial), (16, 32, 4))
        for row in ([], [0, 0], [1, 0], [-1]):
            bad = copy.deepcopy(mask)
            bad["blocks"][0]["ff"] = row
            with self.assertRaises(ValueError):
                compose(None, bad)
            with self.assertRaises(ValueError):
                compose(mask, bad)

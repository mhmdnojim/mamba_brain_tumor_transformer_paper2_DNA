"""Every trainer must be seedable, or a multi-seed comparison is not possible.

Four of the five trainers had no seed control at all until 2026-12-18: weight
init and batch order were whatever the process happened to draw, so two runs of
the same configuration were not comparable and "several seeds" was meaningless.

These tests do two things. The first group reads each trainer's source and
checks the wiring is still there, because the failure mode is silent -- a run
without a seed still trains and still reports a number. The second group proves
the pattern those trainers use actually reproduces.
"""
import ast
import random
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent

TRAINERS = {
    "mamba":    ROOT / "train.py",
    "basset":   ROOT / "basset" / "train_basset.py",
    "hyena":    ROOT / "hyena-dna" / "train_hyena.py",
    "caduceus": ROOT / "caduceus" / "train_caduceus.py",
    "hybrid":   ROOT / "hybrid" / "train_hybrid.py",
}


class TestTrainersAreSeedable(unittest.TestCase):
    """Source-level checks: the wiring exists in every trainer."""

    def test_every_trainer_parses(self):
        for name, path in TRAINERS.items():
            with self.subTest(trainer=name):
                ast.parse(path.read_text(encoding="utf-8"))

    def test_every_trainer_accepts_a_seed_flag(self):
        for name, path in TRAINERS.items():
            with self.subTest(trainer=name):
                self.assertIn('"--seed"', path.read_text(encoding="utf-8"),
                              f"{name} has no --seed argument")

    def test_every_trainer_seeds_all_three_generators(self):
        # Python's random, numpy's, and torch's. Missing any one leaves a
        # source of variation that no seed controls.
        for name, path in TRAINERS.items():
            src = path.read_text(encoding="utf-8")
            for call in ("random.seed(args.seed)",
                         "np.random.seed(args.seed)",
                         "torch.manual_seed(args.seed)"):
                with self.subTest(trainer=name, call=call):
                    self.assertIn(call, src, f"{name} never calls {call}")

    def test_every_trainer_seeds_the_shuffle_order(self):
        # A seeded process still draws a different batch order unless the
        # DataLoader is given its own generator and that generator is re-seeded
        # per epoch -- which is also what makes a resumed run reproducible.
        for name, path in TRAINERS.items():
            src = path.read_text(encoding="utf-8")
            with self.subTest(trainer=name):
                self.assertIn("generator=order", src,
                              f"{name} does not pass a seeded generator to its DataLoader")
                self.assertIn("order.manual_seed(args.seed + epoch)", src,
                              f"{name} does not re-seed the shuffle order each epoch")

    def test_mamba_records_its_training_args_in_the_checkpoint(self):
        # train.py stores a MambaConfig as "config", which is architecture only.
        # Without the training args a checkpoint cannot say what budget produced
        # it, which is what the budget audit in Cell 15e reads.
        src = (ROOT / "train.py").read_text(encoding="utf-8")
        self.assertIn('payload["args"] = vars(args)', src)


class TestSeedingPatternReproduces(unittest.TestCase):
    """Behavioural checks: the pattern the trainers use actually works."""

    @staticmethod
    def _batch_order(seed, epochs=2):
        order = torch.Generator()
        ds = TensorDataset(torch.arange(40).unsqueeze(1).float())
        loader = DataLoader(ds, batch_size=4, shuffle=True, drop_last=True,
                            num_workers=0, generator=order)
        seen = []
        for epoch in range(epochs):
            order.manual_seed(seed + epoch)
            for (batch,) in loader:
                seen.extend(int(v) for v in batch.flatten())
        return seen

    @staticmethod
    def _init_weights(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        return torch.nn.Linear(16, 4).weight.detach().clone()

    def test_same_seed_gives_the_same_batch_order(self):
        self.assertEqual(self._batch_order(42), self._batch_order(42))

    def test_different_seeds_give_different_batch_orders(self):
        self.assertNotEqual(self._batch_order(42), self._batch_order(43))

    def test_each_epoch_shuffles_differently(self):
        # seed + epoch, not seed, or every epoch would present the same order.
        both = self._batch_order(42, epochs=2)
        first, second = both[:40], both[40:]
        self.assertNotEqual(first, second)
        self.assertEqual(sorted(first), sorted(second))   # same data, new order

    def test_same_seed_gives_the_same_initial_weights(self):
        torch.testing.assert_close(self._init_weights(7), self._init_weights(7))

    def test_different_seeds_give_different_initial_weights(self):
        self.assertFalse(torch.equal(self._init_weights(7), self._init_weights(8)))


if __name__ == "__main__":
    unittest.main()

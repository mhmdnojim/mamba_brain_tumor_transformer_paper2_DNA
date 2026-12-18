"""The sealed split must never leak into training.

Cell 5g builds dataset/splits_sealed/, where chr4 + chr14 are the evaluation set
for the matched-budget runs. If a single row of either chromosome reaches
train.csv the runs are worthless and nothing on screen will say so, so the check
belongs in the test suite rather than in a comment.

These tests execute the notebook cell itself, not a copy of its logic, so they
fail if the shipped cell changes.
"""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "train.ipynb"

SEALED = {"chr4", "chr14"}
VAL = {"chr8", "chr21"}
PARKED = {"chr19", "chr22"}

# Roughly the real distribution, scaled down. Exact counts do not matter; the
# point is that every chromosome is present and lands somewhere.
DIST = {f"chr{i}": 40 + i for i in range(1, 23)}
DIST["chrX"] = 30
DIST["chrY"] = 2


def sealed_cell_source():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if "Build dataset/splits_sealed" in src:
            return src
    raise LookupError("Cell 5g is no longer in the notebook")


def write_round_one_splits(root):
    splits = root / "dataset" / "splits"
    splits.mkdir(parents=True)
    rows = {"train": [], "val": [], "test": []}
    for chrom, n in DIST.items():
        name = "val" if chrom in VAL else "test" if chrom in PARKED else "train"
        for i in range(n):
            rows[name].append(
                {"sequence": "ACGT" * 4, "label": str(i % 2), "chrom": chrom})
    for name, rs in rows.items():
        with open(splits / f"{name}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["sequence", "label", "chrom"])
            w.writeheader()
            w.writerows(rs)
    return sum(len(r) for r in rows.values())


def read_chroms(path):
    with open(path, encoding="utf-8", newline="") as f:
        return [r["chrom"] for r in csv.DictReader(f)]


class TestSealedSplits(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.total = write_round_one_splits(self.root)
        self.src = sealed_cell_source()
        self.ns = {"PIPELINE_DIR": str(self.root)}
        exec(compile(self.src, "cell_5g", "exec"), self.ns)
        self.out = self.root / "dataset" / "splits_sealed"

    def tearDown(self):
        self._tmp.cleanup()

    def test_training_never_sees_the_sealed_chromosomes(self):
        seen = set(read_chroms(self.out / "train.csv"))
        self.assertEqual(seen & SEALED, set(),
                         "chr4 or chr14 leaked into training")

    def test_training_never_sees_validation_or_the_parked_set(self):
        seen = set(read_chroms(self.out / "train.csv"))
        self.assertEqual(seen & VAL, set())
        self.assertEqual(seen & PARKED, set())

    def test_the_sealed_set_is_exactly_chr4_and_chr14(self):
        self.assertEqual(set(read_chroms(self.out / "test.csv")), SEALED)

    def test_validation_is_unchanged_from_round_one(self):
        self.assertEqual(set(read_chroms(self.out / "val.csv")), VAL)

    def test_round_one_test_set_is_kept_aside_scoreable(self):
        parked = self.out / "heldout_chr19_chr22.csv"
        self.assertTrue(parked.is_file(), "chr19 + chr22 were not preserved")
        self.assertEqual(set(read_chroms(parked)), PARKED)

    def test_no_row_is_lost_or_duplicated(self):
        counted = sum(len(read_chroms(self.out / f"{n}.csv"))
                      for n in ("train", "val", "test"))
        counted += len(read_chroms(self.out / "heldout_chr19_chr22.csv"))
        self.assertEqual(counted, self.total)

    def test_round_one_splits_are_left_alone(self):
        # The published results must stay reproducible from the original splits.
        original = self.root / "dataset" / "splits"
        self.assertEqual(set(read_chroms(original / "test.csv")), PARKED)
        self.assertEqual(set(read_chroms(original / "val.csv")), VAL)
        self.assertTrue(SEALED <= set(read_chroms(original / "train.csv")))

    def test_rerunning_does_not_rebuild(self):
        stamps = {p.name: p.stat().st_mtime_ns for p in self.out.glob("*.csv")}
        exec(compile(self.src, "cell_5g", "exec"), {"PIPELINE_DIR": str(self.root)})
        after = {p.name: p.stat().st_mtime_ns for p in self.out.glob("*.csv")}
        self.assertEqual(stamps, after, "a second run rewrote the sealed splits")


class TestTrainersDoNotHardcodeTheEvaluationSet(unittest.TestCase):
    """A trainer that names chr19/chr22 in its output would mislabel these runs."""

    TRAINERS = [ROOT / "train.py",
                ROOT / "basset" / "train_basset.py",
                ROOT / "hyena-dna" / "train_hyena.py",
                ROOT / "caduceus" / "train_caduceus.py"]

    def test_test_chroms_is_derived_from_the_data(self):
        for path in self.TRAINERS:
            src = path.read_text(encoding="utf-8")
            with self.subTest(trainer=path.name):
                self.assertNotIn('["chr19", "chr22"]', src,
                                 f"{path.name} still hardcodes its evaluation set")
                self.assertIn("sorted(per_chrom)", src)


if __name__ == "__main__":
    unittest.main()

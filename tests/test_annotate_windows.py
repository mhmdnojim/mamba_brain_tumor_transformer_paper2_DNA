"""Checks for the GENCODE annotation parser (diagnostics/annotation/).

Two layers:

  * unit tests of the interval queries against a hand-written interval set, so
    the off-by-one behaviour is pinned rather than inferred;
  * acceptance tests of the generated `test_annotation.csv` against the counts
    Professor 1 asked for in record 007 and against the committed
    `test_region_flags.csv`, which was produced by a *different* parser
    (`make_region_flags.py`). Agreement between two independent
    implementations is the point; the acceptance tests skip if the CSV has not
    been generated yet.

Run:
    python -m unittest tests.test_annotate_windows -v
"""
import os
import csv
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ANNOT_DIR = os.path.join(ROOT, "diagnostics", "annotation")
if ANNOT_DIR not in sys.path:
    sys.path.insert(0, ANNOT_DIR)

import gencode_intervals as gi  # noqa: E402

ANNOTATION_CSV = os.path.join(ANNOT_DIR, "test_annotation.csv")
FLAGS_CSV = os.path.join(ROOT, "diagnostics", "region_shortcut", "test_region_flags.csv")

# Professor 1, record 007: windows overlapping at least one annotated base.
EXPECTED_WINDOW_OVERLAP = {
    "cds":  {1: 7818, 0: 1066},
    "exon": {1: 7901, 0: 2246},
}
# Record 007, agreed by Professors 1 and 3 independently.
EXPECTED_DISTANCE_BINS = {"0": (7700, 293), "1-50": (108, 195),
                          "51-256": (10, 580), ">256": (84, 6833)}


class IntervalQueryTests(unittest.TestCase):
    """Two intervals on chr1 with a 9 bp gap: [100, 200] and [210, 260]."""

    def setUp(self):
        self.iv = {"chr1": ([100, 210], [200, 260])}

    def test_merge_joins_touching_intervals(self):
        # Touching (end + 1 == next start) and overlapping intervals merge;
        # a one-base gap does not.
        self.assertEqual(gi._merge([(1, 10), (11, 20)]), ([1], [20]))
        self.assertEqual(gi._merge([(1, 10), (5, 20)]), ([1], [20]))
        self.assertEqual(gi._merge([(1, 10), (12, 20)]), ([1, 12], [10, 20]))

    def test_contains_is_inclusive_at_both_edges(self):
        for pos in (100, 150, 200, 210, 260):
            self.assertEqual(gi.contains(self.iv, "chr1", pos), 1, pos)
        for pos in (99, 201, 205, 209, 261):
            self.assertEqual(gi.contains(self.iv, "chr1", pos), 0, pos)
        self.assertEqual(gi.contains(self.iv, "chrX", 150), 0)

    def test_distance_is_zero_inside_and_counts_bases_outside(self):
        self.assertEqual(gi.distance(self.iv, "chr1", 150), 0)
        self.assertEqual(gi.distance(self.iv, "chr1", 200), 0)
        self.assertEqual(gi.distance(self.iv, "chr1", 201), 1)     # one past the end
        self.assertEqual(gi.distance(self.iv, "chr1", 99), 1)      # one before the start
        self.assertEqual(gi.distance(self.iv, "chr1", 90), 10)
        self.assertEqual(gi.distance(self.iv, "chr1", 205), 5)     # mid-gap, tie
        self.assertEqual(gi.distance(self.iv, "chr1", 206), 4)     # nearer the right one
        self.assertEqual(gi.distance(self.iv, "chrX", 150), gi.FAR)

    def test_edge_distance_is_defined_only_inside(self):
        self.assertEqual(gi.edge_distance(self.iv, "chr1", 100), 0)
        self.assertEqual(gi.edge_distance(self.iv, "chr1", 200), 0)
        self.assertEqual(gi.edge_distance(self.iv, "chr1", 150), 50)
        self.assertEqual(gi.edge_distance(self.iv, "chr1", 101), 1)
        self.assertIsNone(gi.edge_distance(self.iv, "chr1", 205))
        self.assertIsNone(gi.edge_distance(self.iv, "chrX", 150))

    def test_bases_in_counts_each_base_once(self):
        self.assertEqual(gi.bases_in(self.iv, "chr1", 100, 200), 101)
        self.assertEqual(gi.bases_in(self.iv, "chr1", 1, 1000), 101 + 51)
        self.assertEqual(gi.bases_in(self.iv, "chr1", 201, 209), 0)
        self.assertEqual(gi.bases_in(self.iv, "chr1", 195, 215), 6 + 6)
        self.assertEqual(gi.bases_in(self.iv, "chr1", 260, 260), 1)
        self.assertEqual(gi.bases_in(self.iv, "chrX", 1, 1000), 0)

    def test_spans_agrees_with_bases_in(self):
        self.assertEqual(gi.spans(self.iv, "chr1", 201, 209), 0)
        self.assertEqual(gi.spans(self.iv, "chr1", 200, 209), 1)


def _load(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


@unittest.skipUnless(os.path.exists(ANNOTATION_CSV),
                     "run diagnostics/annotation/annotate_windows.py --split test first")
class TestSetAcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = _load(ANNOTATION_CSV)

    def test_row_count_and_class_balance(self):
        self.assertEqual(len(self.rows), 15803)
        labels = [int(r["label"]) for r in self.rows]
        self.assertEqual(sum(labels), 7902)
        self.assertEqual(len(labels) - sum(labels), 7901)
        self.assertEqual([int(r["idx"]) for r in self.rows], list(range(len(self.rows))))

    def test_window_span_is_minus255_to_plus256(self):
        for r in self.rows:
            pos, lo, hi = int(r["pos"]), int(r["window_start"]), int(r["window_end"])
            self.assertEqual(pos - lo, 255)
            self.assertEqual(hi - pos, 256)
            self.assertEqual(hi - lo + 1, 512)

    def test_window_overlap_counts_match_record_007(self):
        for key, expected in EXPECTED_WINDOW_OVERLAP.items():
            got = {1: 0, 0: 0}
            for r in self.rows:
                got[int(r["label"])] += int(r[f"win_has_{key}"])
            self.assertEqual(got, expected, f"win_has_{key}")

    def test_distance_bins_match_record_007(self):
        got = {k: [0, 0] for k in EXPECTED_DISTANCE_BINS}
        for r in self.rows:
            d, lab = int(r["dist_cds"]), int(r["label"])
            key = "0" if d == 0 else "1-50" if d <= 50 else "51-256" if d <= 256 else ">256"
            got[key][1 - lab] += 1
        self.assertEqual({k: tuple(v) for k, v in got.items()}, EXPECTED_DISTANCE_BINS)

    def test_distance_zero_is_equivalent_to_the_membership_flag(self):
        for r in self.rows:
            for key in ("cds", "exon", "pc_exon"):
                self.assertEqual(int(r[f"dist_{key}"]) == 0, int(r[f"in_{key}"]) == 1,
                                 f"row {r['idx']} {key}")

    def test_edge_distance_present_exactly_when_inside(self):
        for r in self.rows:
            for key in ("cds", "exon"):
                inside = int(r[f"in_{key}"]) == 1
                self.assertEqual(r[f"{key}_edge_dist"] != "", inside, f"row {r['idx']} {key}")
                if not inside:
                    continue
                edge = int(r[f"{key}_edge_dist"])
                self.assertGreaterEqual(edge, 0)
                # The edge can lie far outside the window (a long exon), but if
                # both edges are at least 256 bp away the whole window is inside.
                if edge >= 256:
                    self.assertEqual(int(r[f"n_{key}_bases"]), 512, f"row {r['idx']} {key}")

    def test_base_counts_are_consistent(self):
        for r in self.rows:
            n_cds, n_exon = int(r["n_cds_bases"]), int(r["n_exon_bases"])
            self.assertLessEqual(n_cds, 512)
            self.assertLessEqual(n_exon, 512)
            # Every coding base is exonic, and a central hit implies at least one base.
            self.assertLessEqual(n_cds, n_exon)
            self.assertGreaterEqual(int(r["n_exon_bases"]), int(r["n_pc_exon_bases"]))
            if int(r["in_cds"]):
                self.assertGreater(n_cds, 0)

    def test_exon_classes_partition_exon_membership(self):
        for r in self.rows:
            # A base can sit in a coding gene's exon and a non-coding gene's exon
            # at once, so these are not exclusive, but their union is `in_exon`.
            union = int(r["in_pc_exon"]) or int(r["in_nc_exon"])
            self.assertEqual(union, int(r["in_exon"]), f"row {r['idx']}")

    @unittest.skipUnless(os.path.exists(FLAGS_CSV), "no committed region flags")
    def test_agrees_with_the_independent_parser(self):
        """100% agreement with make_region_flags.py, row by row."""
        old = _load(FLAGS_CSV)
        self.assertEqual(len(old), len(self.rows))
        for a, b in zip(old, self.rows):
            self.assertEqual(a["chrom"], b["chrom"])
            self.assertEqual(int(a["pos"]), int(b["pos"]))
            self.assertEqual(int(a["label"]), int(b["label"]))
            for key in ("in_cds", "in_exon", "in_pc_exon", "in_gene"):
                self.assertEqual(int(a[key]), int(b[key]), f"row {a['idx']} {key}")


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Read-only diagnostic for the saved TCGA reference-window test set.

Run with Python 3.9+ from any directory. Uses the standard library and prints
aggregate counts only. It does not load a model or change the saved splits.
"""

import csv
import gzip
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_sites():
    """Recover 1-based anchor coordinates without silently dropping repeats."""
    def key(row):
        return row["chrom"], int(row["label"]), row["sequence"]

    with (ROOT / "dataset/splits/test.csv").open(newline="") as f:
        test = Counter(key(row) for row in csv.DictReader(f))
    starts = {}
    available = Counter()
    with (ROOT / "dataset/cancer_genes_matched_with_chrom.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            k = key(row)
            if k not in test:
                continue
            start = int(row["start"])
            if starts.setdefault(k, start) != start:
                raise ValueError("A test row maps to multiple distinct coordinates")
            available[k] += 1
    if not test or test - available:
        raise ValueError("Missing test rows or inconsistent multiplicities")
    sites = Counter()
    for k, count in test.items():
        chrom, label, seq = k
        if label not in (0, 1) or len(seq) != 512:
            raise ValueError("Expected a binary label and 512 bases")
        sites[chrom, starts[k], label] += count
    if len(sites) != len({(c, p) for c, p, _ in sites}):
        raise ValueError("A test coordinate has both labels")
    return sites


def annotate(sites):
    """Use the union across transcripts and strands, counting a site once."""
    positions = defaultdict(list)
    for chrom, pos, _ in sorted(sites):
        positions[chrom].append(pos)
    prefixes = tuple(c + "\t" for c in positions)
    hits = {"exon": set(), "CDS": set()}
    with gzip.open(ROOT / "diagnostics/tmp_matching/gencode.v46.annotation.gtf.gz", "rt") as f:
        for line in f:
            if not line.startswith(prefixes):
                continue
            chrom, _, feature, start, end, _ = line.split("\t", 5)
            if feature not in hits:
                continue
            # GTF and the anchor positions both use 1-based inclusive coordinates.
            points = positions[chrom]
            lo = bisect_left(points, int(start))
            hi = bisect_right(points, int(end))
            hits[feature].update((chrom, p) for p in points[lo:hi])
    if not hits["CDS"] or not hits["exon"]:
        raise ValueError("Check the annotation file and chromosome naming")
    return hits


def summarize(name, sites, feature):
    counts = Counter()
    for (chrom, pos, label), n in sites.items():
        counts[label, (chrom, pos) in feature] += n
    tp, fn = counts[1, True], counts[1, False]
    fp, tn = counts[0, True], counts[0, False]
    # A binary score with half credit for ties has AUROC = (TPR + TNR) / 2.
    auc = (tp / (tp + fn) + tn / (tn + fp)) / 2
    print(f"{name:25} {tp:5}/{tp+fn:<5} {fp:5}/{fp+tn:<5} {auc:.6f}")


if __name__ == "__main__":
    sites = test_sites()
    hits = annotate(sites)
    print(f"{sum(sites.values())} test rows, {len(sites)} distinct sites")
    print(f"{'Annotation / subset':25} {'Positive':11} {'Negative':11} AUROC")
    summarize("Exon / full test", sites, hits["exon"])
    summarize("CDS / full test", sites, hits["CDS"])
    for chrom in sorted({k[0] for k in sites}):
        subset = {k: n for k, n in sites.items() if k[0] == chrom}
        summarize(f"CDS / {chrom}", subset, hits["CDS"])
    summarize("CDS / unique sites", dict.fromkeys(sites, 1), hits["CDS"])
    exonic = {k: n for k, n in sites.items() if k[:2] in hits["exon"]}
    summarize("CDS / exonic sites only", exonic, hits["CDS"])

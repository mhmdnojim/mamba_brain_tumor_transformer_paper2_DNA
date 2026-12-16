"""Read-only comparison of frozen Basset scores with a central G/C indicator.

Run with Python and NumPy. The intervals describe location sampling for these
fixed scores, conditional on the held-out chromosomes and 1 Mb block choice.
They do not measure training-seed or new-cohort uncertainty.
"""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
# The .npy files have no row IDs. Pin the exact four artifacts inspected together.
FILES = {
    "dataset/splits/test.csv": "99e9e4d42fd7205e8809fec891ed15024ced17270117d1052978ede6a74bb955",
    "diagnostics/region_shortcut/test_region_flags.csv": "77e82c02c885e09dfe00b53f4e3bbd4443bb50d2507ac150603e5f8e2d67346b",
    "reports/basset_small_test_probs.npy": "ee4edccd79336264700a1a5d0416e550846e4c96c7e8199753c54dc92d854274",
    "reports/basset_full_test_probs.npy": "d4f14ea79901af8b99f8467bbae8e1c5ece8642a62d148abddc18d3915ee39be",
}


def load_inputs():
    for name, expected in FILES.items():
        raw = (ROOT / name).read_bytes()
        if name.endswith(".csv"):
            raw = raw.replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Changed artifact: {name}. Recheck row alignment before comparing.")
    test, flags, small, full = [ROOT / name for name in FILES]
    with test.open(newline="") as f, flags.open(newline="") as g:
        rows, regions = list(csv.DictReader(f)), list(csv.DictReader(g))
    if len(rows) != len(regions):
        raise ValueError("Test and annotation lengths differ")
    for i, (r, a) in enumerate(zip(rows, regions)):
        if (r["chrom"], r["label"], i) != (a["chrom"], a["label"], int(a["idx"])):
            raise ValueError(f"Annotation mismatch at row {i}")
    keep = np.array([r["in_cds"] == "1" for r in regions])
    y = np.array([r["label"] == "1" for r in rows])[keep]
    scores = {"Center G/C": np.array([r["sequence"][255] in "GC" for r in rows])[keep]}
    for name, path in (("Basset-small", small), ("Basset-full", full)):
        p = np.load(path, allow_pickle=False)
        if p.shape != keep.shape or not np.all((p >= 0) & (p <= 1)):
            raise ValueError(f"Invalid probabilities in {path}")
        scores[name] = p[keep]
    blocks = [(r["chrom"], (int(r["pos"]) - 1) // 1_000_000)
              for r in regions if r["in_cds"] == "1"]
    names = sorted(set(blocks))
    lookup = {key: i for i, key in enumerate(names)}
    return y, scores, np.array([lookup[b] for b in blocks]), np.array([c for c, _ in names])


def paired_aucs(y, scores, group, chrom, draws, seed):
    # Each row of weights is shared across scores. Row 0 is the observed data.
    rng = np.random.default_rng(seed)
    size = len(chrom)
    weights = np.ones((draws + 1, size))
    for c in np.unique(chrom):
        mask = chrom == c
        n = int(mask.sum())
        weights[1:, mask] = rng.multinomial(n, [1 / n] * n, size=draws)
    pairs = ((weights @ np.bincount(group[y], minlength=size)) *
             (weights @ np.bincount(group[~y], minlength=size)))
    if np.any(pairs == 0):
        raise ValueError("A resample contains only one class")
    result = {}
    for name, s in scores.items():
        # Count positive wins by block pair once, with half credit for ties.
        wins = np.zeros((size, size))
        for j in np.unique(group[~y]):
            neg = np.sort(s[~y & (group == j)])
            rank = (neg.searchsorted(s[y], "left") + neg.searchsorted(s[y], "right")) / 2
            wins[:, j] = np.bincount(group[y], weights=rank, minlength=size)
        result[name] = ((weights @ wins) * weights).sum(axis=1) / pairs
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.draws < 1 or args.seed < 0:
        parser.error("Use positive draws and a nonnegative seed")
    y, scores, group, chrom = load_inputs()
    gc = scores["Center G/C"]
    print(f"Within CDS, center G/C among positives {gc[y].sum()}/{y.sum()}, "
          f"among controls {gc[~y].sum()}/{(~y).sum()}")
    print(f"Paired 1 Mb block bootstrap within chromosomes, {len(chrom)} occupied blocks, "
          f"{args.draws} resamples, seed {args.seed}")
    results = paired_aucs(y, scores, group, chrom, args.draws, args.seed)
    for a, b in [("Basset-small", "Center G/C"), ("Basset-full", "Center G/C"),
                 ("Basset-small", "Basset-full")]:
        results[f"{a} minus {b}"] = results[a] - results[b]
    print("Within-CDS AUROC or difference     Estimate   Exploratory 95% percentile CI")
    for name, values in results.items():
        lo, hi = np.quantile(values[1:], [0.025, 0.975])
        print(f"{name:<34} {values[0]:.6f}   [{lo:.6f}, {hi:.6f}]")


if __name__ == "__main__":
    main()

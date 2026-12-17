"""
The group's agreed interval estimator, in one place.

`compare_center_baseline.py` introduced it and Professors 1, 2, 3 and 4 all used
it in records 003-007: resample 1 Mb genomic blocks within each chromosome, with
one set of resample weights shared across every score, so differences between
scores are paired. Windows a few hundred bases apart are not independent, which
is why this is preferred to DeLong intervals here.

Two things it does not measure, stated wherever it is reported: training-seed
variation (one checkpoint per model) and new-cohort variation (two held-out
chromosomes of one dataset).

The AUROC kernel is `paired_aucs`, unchanged in behaviour from
`diagnostics/region_shortcut/compare_center_baseline.py`; `block_bootstrap` is
the general entry point that builds blocks from (chrom, pos) and prints a table.
"""
import numpy as np

BLOCK = 1_000_000


def paired_aucs(y, scores, group, chrom, draws, seed):
    """Row 0 of each returned array is the observed value; rows 1.. are resamples.

    y:      boolean labels
    scores: {name: array}, all the same length as y
    group:  block index per row
    chrom:  chromosome name per *block* (length = number of blocks)
    """
    rng = np.random.default_rng(seed)
    size = len(chrom)
    weights = np.ones((draws + 1, size))
    for c in np.unique(chrom):
        mask = chrom == c
        n = int(mask.sum())
        weights[1:, mask] = rng.multinomial(n, [1 / n] * n, size=draws)
    pairs = ((weights @ np.bincount(group[y], minlength=size)) *
             (weights @ np.bincount(group[~y], minlength=size)))
    usable = pairs > 0
    if not usable[0]:
        raise ValueError("the observed data contain only one class")
    result = {}
    for name, s in scores.items():
        # Count positive wins by block pair once, with half credit for ties.
        wins = np.zeros((size, size))
        for j in np.unique(group[~y]):
            neg = np.sort(s[~y & (group == j)])
            rank = (neg.searchsorted(s[y], "left") + neg.searchsorted(s[y], "right")) / 2
            wins[:, j] = np.bincount(group[y], weights=rank, minlength=size)
        values = np.full(draws + 1, np.nan)
        num = ((weights @ wins) * weights).sum(axis=1)
        values[usable] = num[usable] / pairs[usable]
        result[name] = values
    return result, usable


def build_blocks(chrom, pos):
    """(chrom, pos) per row -> (block index per row, chromosome per block)."""
    keys = [(c, int(p) // BLOCK) for c, p in zip(chrom, pos)]
    names = sorted(set(keys))
    lookup = {k: i for i, k in enumerate(names)}
    return (np.array([lookup[k] for k in keys]),
            np.array([c for c, _ in names]))


def block_bootstrap(y, scores, chrom, pos, draws=5000, seed=42,
                    differences=(), quiet=False):
    """Run the estimator and print one table. Returns a JSON-ready dict."""
    y = np.asarray(y, dtype=bool)
    group, block_chrom = build_blocks(chrom, pos)
    values, usable = paired_aucs(y, scores, group, block_chrom, draws, seed)
    for a, b in differences:
        if a in values and b in values:
            values[f"{a} minus {b}"] = values[a] - values[b]

    n_usable = int(usable[1:].sum())
    if not quiet:
        print(f"    {len(block_chrom)} occupied 1 Mb blocks, {n_usable}/{draws} "
              f"usable resamples, seed {seed}")
        width = max(len(k) for k in values)
        print(f"    {'score or difference':<{width}}  {'estimate':>9}   "
              f"exploratory 95% percentile CI")
    table = {"n_blocks": int(len(block_chrom)), "draws": int(draws),
             "usable_resamples": n_usable, "seed": int(seed), "values": {}}
    for name, v in values.items():
        lo, hi = np.nanquantile(v[1:], [0.025, 0.975])
        table["values"][name] = {"estimate": round(float(v[0]), 6),
                                 "ci_low": round(float(lo), 6),
                                 "ci_high": round(float(hi), 6)}
        if not quiet:
            print(f"    {name:<{width}}  {v[0]:>9.4f}   [{lo:.4f}, {hi:.4f}]")
    return table

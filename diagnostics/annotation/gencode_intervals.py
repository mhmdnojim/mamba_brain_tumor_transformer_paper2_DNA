"""
GENCODE intervals: one parse, every annotation the region analysis needs.

`make_region_flags.py` keeps only the centre-base flags for exon / CDS / gene /
protein-coding exon. Records 005-008 showed that is not enough:

  * the coding flag is a 0.9687 shortcut and distance to the nearest coding base
    is a 0.9737 shortcut, so distance has to be measured, not just membership;
  * the 84 test positives with no coding base anywhere in their window are
    almost all exons of *non-coding* genes, so exon membership has to be split
    by gene biotype;
  * inside coding sequence, distance to the nearest coding base is 0 for every
    row, so the within-coding comparison needs distance to the nearest coding
    *boundary* and the number of annotated bases in the window instead.

This module parses the GTF once and exposes all of it. Positions are 1-based
inclusive throughout, matching the GTF and `make_region_flags.py`.

`make_region_flags.py` is deliberately left untouched: it is an independent
second implementation, and `tests/test_annotate_windows.py` checks this module
against it rather than replacing it.
"""
import gzip
import bisect
import collections

# A distance larger than any window, used when a chromosome has no such feature.
FAR = 10 ** 9

# feature key -> (GTF feature type, required gene_type or None, exclude gene_type or None)
FEATURE_SPECS = {
    "cds":     ("CDS",  None,             None),
    "exon":    ("exon", None,             None),
    "pc_exon": ("exon", "protein_coding", None),
    "nc_exon": ("exon", None,             "protein_coding"),
    "utr":     ("UTR",  None,             None),
    "gene":    ("gene", None,             None),
    "pc_gene": ("gene", "protein_coding", None),
}


def _gene_type(attr):
    i = attr.find('gene_type "')
    if i < 0:
        return ""
    i += 11
    j = attr.find('"', i)
    return attr[i:j]


def _merge(pairs):
    """Sorted (start, end) pairs -> merged, touching intervals joined."""
    pairs.sort()
    merged = []
    for s, e in pairs:
        if merged and s <= merged[-1][1] + 1:
            if e > merged[-1][1]:
                merged[-1][1] = e
        else:
            merged.append([s, e])
    return ([m[0] for m in merged], [m[1] for m in merged])


def load(gtf_path, chroms=None, verbose=True):
    """Parse a GENCODE GTF into {feature: {chrom: (starts, ends)}}.

    `chroms`: optional set of chromosome names to keep (a big speed-up when only
    the test chromosomes matter).
    """
    raw = {k: collections.defaultdict(list) for k in FEATURE_SPECS}
    wanted_types = {spec[0] for spec in FEATURE_SPECS.values()}
    with gzip.open(gtf_path, "rt") as fh:
        for line in fh:
            if line[0] == "#":
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            chrom, feat = parts[0], parts[2]
            if feat not in wanted_types:
                continue
            if chroms is not None and chrom not in chroms:
                continue
            start, end, attr = int(parts[3]), int(parts[4]), parts[8]
            gtype = None
            for key, (want_feat, need, exclude) in FEATURE_SPECS.items():
                if feat != want_feat:
                    continue
                if need is not None or exclude is not None:
                    if gtype is None:
                        gtype = _gene_type(attr)
                    if need is not None and gtype != need:
                        continue
                    if exclude is not None and gtype == exclude:
                        continue
                raw[key][chrom].append((start, end))

    out = {}
    for key, per_chrom in raw.items():
        out[key] = {c: _merge(lst) for c, lst in per_chrom.items()}
        if verbose:
            n = sum(len(v[0]) for v in out[key].values())
            print(f"  {key:<8s} {n:>9,} merged intervals")
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  queries — every one takes the per-feature dict {chrom: (starts, ends)}
# ─────────────────────────────────────────────────────────────────────────────
def _locate(iv, chrom, pos):
    """(starts, ends, j) where j indexes the last interval starting at or before pos."""
    if chrom not in iv:
        return None, None, -1
    starts, ends = iv[chrom]
    return starts, ends, bisect.bisect_right(starts, pos) - 1


def contains(iv, chrom, pos):
    starts, ends, j = _locate(iv, chrom, pos)
    return 1 if (j >= 0 and ends[j] >= pos) else 0


def distance(iv, chrom, pos):
    """Base pairs from `pos` to the nearest annotated base; 0 when inside one."""
    starts, ends, j = _locate(iv, chrom, pos)
    if starts is None:
        return FAR
    best = FAR
    if j >= 0:
        if ends[j] >= pos:
            return 0
        best = pos - ends[j]
    if j + 1 < len(starts):
        best = min(best, starts[j + 1] - pos)
    return best


def edge_distance(iv, chrom, pos):
    """Inside an interval: bases to its nearest edge (0 = `pos` is the edge base).

    Outside: None. This is the within-coding replacement for `distance`, which
    is identically 0 there.
    """
    starts, ends, j = _locate(iv, chrom, pos)
    if j < 0 or starts is None or ends[j] < pos:
        return None
    return min(pos - starts[j], ends[j] - pos)


def bases_in(iv, chrom, lo, hi):
    """Annotated bases inside the inclusive window [lo, hi]."""
    if chrom not in iv:
        return 0
    starts, ends = iv[chrom]
    total = 0
    j = max(bisect.bisect_right(starts, lo) - 1, 0)
    for k in range(j, len(starts)):
        if starts[k] > hi:
            break
        overlap = min(ends[k], hi) - max(starts[k], lo) + 1
        if overlap > 0:
            total += overlap
    return total


def spans(iv, chrom, lo, hi):
    """Does any annotated base fall inside the inclusive window [lo, hi]?"""
    return 1 if bases_in(iv, chrom, lo, hi) > 0 else 0

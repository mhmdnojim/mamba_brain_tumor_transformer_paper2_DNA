"""
Verify an annotation CSV against a direct per-base mask of the GTF.

Record 008 (Professor 1) reports checking "the interval sums against direct
per-base masks". This is that check, written so anyone can re-run it: it
rebuilds every annotation column from a boolean array with one element per
genomic base, set straight from the GTF lines, and compares it to the CSV
`annotate_windows.py` produced.

The check is deliberately independent of the parser under test:

  * no interval merging -- a base covered by forty transcripts is simply set
    `True` forty times, so an error in `_merge` cannot hide here;
  * no shared window arithmetic -- the window is re-derived from `pos` and the
    inclusive 255/256 convention, and `window_start` / `window_end` are checked
    against it rather than used;
  * distances are found by walking outward from the centre base one base at a
    time, not by binary search over interval starts;
  * the `gene_type` filter is re-read from the attribute column here rather
    than imported from `gencode_intervals.py`.

It is slow and memory-hungry by design (one mask per chromosome per feature,
built and freed in turn). That is the point: the fast implementation is the one
being tested.

Run:
    python diagnostics/annotation/verify_perbase.py --split test
    python diagnostics/annotation/verify_perbase.py --split val
    python diagnostics/annotation/verify_perbase.py --split test --features cds,exon

Exit status is 1 if any column disagrees.
"""
import os
import csv
import gzip
import array
import argparse
import collections

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

LEFT, RIGHT = 255, 256     # the inclusive window is pos-255 .. pos+256
PAD = 1024                 # zero tail, so a scan off the end finds no feature

# feature key -> (GTF feature type, required gene_type, excluded gene_type)
FEATURES = {
    "cds":     ("CDS",  None,             None),
    "exon":    ("exon", None,             None),
    "pc_exon": ("exon", "protein_coding", None),
    "nc_exon": ("exon", None,             "protein_coding"),
    "utr":     ("UTR",  None,             None),
    "gene":    ("gene", None,             None),
    "pc_gene": ("gene", "protein_coding", None),
}
# which columns exist in the CSV for each feature
BASE_COUNTS = {"cds", "exon", "pc_exon", "utr"}
DISTANCES = {"cds", "exon", "pc_exon"}
EDGE_DISTANCES = {"cds", "exon"}
WIN_HAS = {"cds", "exon"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=DEFAULT_ROOT)
    p.add_argument("--split", default="test", help="test, val or train")
    p.add_argument("--csv", default=None,
                   help="default: diagnostics/annotation/<split>_annotation.csv")
    p.add_argument("--gtf", default=None)
    p.add_argument("--features", default=",".join(FEATURES),
                   help="comma-separated subset of " + ",".join(FEATURES))
    p.add_argument("--max_scan", type=int, default=50_000,
                   help="outward scan bound for distance checks")
    p.add_argument("--limit", type=int, default=0,
                   help="check only the first N rows of each chromosome (0 = all)")
    return p.parse_args()


def gene_type(attr):
    i = attr.find('gene_type "')
    if i < 0:
        return ""
    i += 11
    return attr[i:attr.find('"', i)]


def read_gtf(path, keys, chroms):
    """One pass -> {(chrom, key): array('i') of flat start, end, start, end...}"""
    wanted = collections.defaultdict(list)       # gtf feature type -> [keys]
    for k in keys:
        wanted[FEATURES[k][0]].append(k)
    store = collections.defaultdict(lambda: array.array("i"))
    ends = collections.Counter()
    used = 0
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line[0] == "#":
                continue
            f = line.rstrip("\n").split("\t")
            if f[0] not in chroms or f[2] not in wanted:
                continue
            start, end = int(f[3]), int(f[4])
            gt = None
            for k in wanted[f[2]]:
                _, need, drop = FEATURES[k]
                if need is not None or drop is not None:
                    if gt is None:
                        gt = gene_type(f[8])
                    if need is not None and gt != need:
                        continue
                    if drop is not None and gt == drop:
                        continue
                store[(f[0], k)].extend((start, end))
                used += 1
            ends[f[0]] = max(ends[f[0]], end)
    print(f"  GTF records used: {used:,}")
    return store, ends


def build_mask(flat, size):
    mask = bytearray(size)
    one = b"\x01"
    for i in range(0, len(flat), 2):
        s, e = flat[i], flat[i + 1]
        mask[s - 1:e] = one * (e - s + 1)
    return mask


def scan_distance(mask, pos, bound):
    """Bases from pos to the nearest set base, searching outward from pos.

    Uses find / rfind over the raw mask rather than any index of the intervals,
    so the answer comes from the bases themselves. Returns None when no set base
    lies within `bound`.
    """
    if mask[pos - 1]:
        return 0
    n = len(mask)
    right = mask.find(1, pos, min(n, pos + bound))
    left = mask.rfind(1, max(0, pos - 1 - bound), pos - 1)
    best = None
    if right >= 0:
        best = right - (pos - 1)
    if left >= 0:
        d = (pos - 1) - left
        best = d if best is None else min(best, d)
    return best


def scan_edge_distance(mask, pos, bound):
    """Bases from pos to the nearest edge of the interval holding it.

    0 means pos is the edge base. Returns None when pos is outside the feature,
    which is what the CSV writes as an empty field.
    """
    if not mask[pos - 1]:
        return None
    n = len(mask)
    right = mask.find(0, pos - 1, min(n, pos + bound + 1))
    left = mask.rfind(0, max(0, pos - 2 - bound), pos - 1)
    best = None
    if right >= 0:
        best = right - pos                     # last set base is right-1
    if left >= 0:
        d = pos - 2 - left                     # first set base is left+1
        best = d if best is None else min(best, d)
    return best


def main():
    a = parse_args()
    keys = [k.strip() for k in a.features.split(",") if k.strip()]
    for k in keys:
        if k not in FEATURES:
            raise SystemExit(f"unknown feature {k!r}; choose from {', '.join(FEATURES)}")

    csv_path = a.csv or os.path.join(a.root, "diagnostics", "annotation",
                                     f"{a.split}_annotation.csv")
    gtf = a.gtf or os.path.join(a.root, "diagnostics", "tmp_matching",
                                "gencode.v46.annotation.gtf.gz")
    for p in (csv_path, gtf):
        if not os.path.exists(p):
            raise SystemExit(f"not found: {p}")

    with open(csv_path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    by_chrom = collections.defaultdict(list)
    for r in rows:
        by_chrom[r["chrom"]].append(r)
    print(f"{csv_path}: {len(rows):,} rows on {len(by_chrom)} chromosomes")
    print(f"features: {', '.join(keys)}")

    store, gtf_ends = read_gtf(gtf, keys, set(by_chrom))

    bad = collections.Counter()
    checked = collections.Counter()
    boundary = []                    # Professor 1's dist == 256, zero bases case
    missing_mask = []

    for chrom in sorted(by_chrom):
        crows = by_chrom[chrom]
        if a.limit:
            crows = crows[:a.limit]
        size = max(gtf_ends[chrom], max(int(r["window_end"]) for r in crows)) + PAD
        print(f"{chrom}: {len(crows):,} rows, mask size {size:,}")

        for r in crows:
            centre = int(r["pos"])
            if (centre - int(r["window_start"]),
                    int(r["window_end"]) - centre) != (LEFT, RIGHT):
                bad["window_span"] += 1
            checked["window_span"] += 1

        for key in keys:
            flat = store.get((chrom, key))
            if flat is None:
                missing_mask.append(f"{chrom}/{key}")
                continue
            mask = build_mask(flat, size)
            for r in crows:
                pos = int(r["pos"])
                ws, we = pos - LEFT, pos + RIGHT

                got = int(bool(mask[pos - 1]))
                checked[f"in_{key}"] += 1
                if got != int(r[f"in_{key}"]):
                    bad[f"in_{key}"] += 1

                if key in BASE_COUNTS:
                    n = sum(mask[ws - 1:we])
                    checked[f"n_{key}_bases"] += 1
                    if n != int(r[f"n_{key}_bases"]):
                        bad[f"n_{key}_bases"] += 1
                    if key in WIN_HAS:
                        checked[f"win_has_{key}"] += 1
                        if int(n > 0) != int(r[f"win_has_{key}"]):
                            bad[f"win_has_{key}"] += 1
                    if key == "cds" and n == 0 and int(r["dist_cds"]) == 256:
                        boundary.append((r["label"], chrom, pos,
                                         bool(mask[pos - 257]), bool(mask[pos + 255])))

                if key in DISTANCES:
                    d = scan_distance(mask, pos, a.max_scan)
                    stated = int(r[f"dist_{key}"])
                    checked[f"dist_{key}"] += 1
                    if d is None:
                        if stated <= a.max_scan:
                            bad[f"dist_{key}"] += 1
                    elif d != stated:
                        bad[f"dist_{key}"] += 1

                if key in EDGE_DISTANCES:
                    e = scan_edge_distance(mask, pos, a.max_scan)
                    stated = r[f"{key}_edge_dist"]
                    checked[f"{key}_edge_dist"] += 1
                    if e is None:
                        if stated != "":
                            bad[f"{key}_edge_dist"] += 1
                    elif stated == "" or e != int(stated):
                        bad[f"{key}_edge_dist"] += 1
            del mask

    print("\ncolumn                 checked   mismatches")
    for col in sorted(checked):
        print(f"  {col:<20} {checked[col]:>9,}   {bad[col]:>10,}")
    if missing_mask:
        print("\nno GTF records on: " + ", ".join(missing_mask))

    if boundary:
        print(f"\nrows whose nearest coding base is exactly 256 bp away with no "
              f"coding base in the window: {len(boundary)}")
        print("  (only possible on the left: pos-256 is outside the window, "
              "pos+256 is inside it)")
        for lab, c, pos, left, right in boundary:
            print(f"  label={lab} {c}:{pos}  coding at pos-256: {left}  "
                  f"at pos+256: {right}")

    total = sum(bad.values())
    print(f"\n{'PASS' if total == 0 else 'FAIL'}: {total:,} mismatches over "
          f"{sum(checked.values()):,} comparisons")
    raise SystemExit(0 if total == 0 else 1)


if __name__ == "__main__":
    main()

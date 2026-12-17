"""
Stage 4d -- Arm C: controls drawn from coding sequence, matched inside it.

Why this exists
---------------
The shipped controls (stage 4c) carry `matched_region: "any"`: region matching
was never applied. The consequence, established across discussion records
001-008 and confirmed by `diagnostics/annotation/annotation_baseline.py`:

  * the coding flag alone scores AUROC 0.9687 on the test set;
  * distance to the nearest coding base scores 0.9737;
  * a model fitted on GENCODE annotations alone, with no DNA whatsoever,
    scores 0.9834 -- above every trained network in the benchmark.

So the published comparison largely measures where exome capture looked, not
what the sequence says. The one population where that is not true is the inside
of coding sequence: there the annotation model falls to 0.5906 while
Basset-small reaches 0.6629 (paired difference +0.0723, 95% CI +0.0230 to
+0.1204). That stratum currently holds 7,700 test positives against just 293
controls, which is why it cannot settle anything.

This script fixes the control side. Every control centre is drawn from coding
sequence on the same chromosome as its positive, and matched to that positive on
the variables that still separate the two classes *within* coding sequence:

  1. chromosome                                (exact)
  2. distance to the nearest coding boundary   (same bin)
  3. coding bases in the window                (same bin)
  4. GC content of the window                  (|difference| <= --gc_tol)

Positives are restricted to the primary population Professor 1 proposed in
record 007: distinct single-nucleotide sites whose centre base is coding.
A positive for which no control can be found is dropped, and both the kept
positives and their controls are written out, so the two files are a paired set.

Inputs (all already in the repository)
  sequences/*_windows.jsonl.gz                         positives
  variants/*_variants.tsv.gz                           positions to exclude
  GRCh38_no_alt.fna (+ .fai)                           reference
  diagnostics/tmp_matching/gencode.v46.annotation.gtf.gz

Outputs
  sequences/cancer_windows_cdsmatched.jsonl.gz         kept positives
  sequences/normals_windows_cdsmatched.jsonl.gz        their paired controls
  reports/arm_c_matching.json                          before/after distributions

Then rebuild the dataset and re-split by chromosome:
  python 05_build_csv.py \
      --positives sequences/cancer_windows_cdsmatched.jsonl.gz \
      --negatives sequences/normals_windows_cdsmatched.jsonl.gz \
      --out cancer_genes_cdsmatched.csv

Run:
  python 04d_generate_negatives_cds_matched.py --ref GRCh38_no_alt.fna
  python 04d_generate_negatives_cds_matched.py --chroms chr21   # smoke test
"""
from __future__ import annotations

import os
import sys
import gzip
import json
import time
import bisect
import random
import argparse
import statistics
import collections
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "diagnostics" / "annotation"))
import gencode_intervals as gi  # noqa: E402

WINDOW, LEFT, RIGHT = 512, 255, 256
BUFFER = 512          # exclude +/- this many bp around every known variant

# Matching bins. Values are inclusive upper bounds; anything above is its own bin.
EDGE_BINS = [0, 1, 2, 5, 10, 20, 50, 100, 200]
CDS_BASE_BINS = [64, 128, 192, 256, 320, 384, 448, 511]


def bin_of(value, edges):
    return bisect.bisect_left(edges, value)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref", default=str(ROOT / "GRCh38_no_alt.fna"))
    p.add_argument("--gtf", default=str(ROOT / "diagnostics" / "tmp_matching" /
                                        "gencode.v46.annotation.gtf.gz"))
    p.add_argument("--seq_dir", default=str(ROOT / "sequences"))
    p.add_argument("--var_dir", default=str(ROOT / "variants"))
    p.add_argument("--out_neg", default=None,
                   help="default: sequences/normals_windows_cdsmatched.jsonl.gz")
    p.add_argument("--out_pos", default=None,
                   help="default: sequences/cancer_windows_cdsmatched.jsonl.gz")
    p.add_argument("--report", default=str(ROOT / "reports" / "arm_c_matching.json"))
    p.add_argument("--gc_tol", type=float, default=0.02)
    p.add_argument("--oversample", type=int, default=20,
                   help="candidate coding positions pooled per positive")
    p.add_argument("--max_tries", type=int, default=400,
                   help="extra targeted draws for a positive the pool cannot match")
    p.add_argument("--min_spacing", type=int, default=512,
                   help="minimum distance between two chosen controls")
    p.add_argument("--keep_indels", action="store_true",
                   help="keep non-SNP positives (record 007 recommends dropping them)")
    p.add_argument("--keep_duplicate_sites", action="store_true",
                   help="keep every sample at a recurrent site, not one per site")
    p.add_argument("--chroms", default=None,
                   help="comma-separated subset, for a smoke test")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def gc_fraction(seq):
    return (seq.count("G") + seq.count("C")) / len(seq) if seq else 0.0


# ─────────────────────────────────────────────────────────────────────────────
#  inputs
# ─────────────────────────────────────────────────────────────────────────────
def load_positives(seq_dir):
    records = []
    for path in sorted(Path(seq_dir).glob("*_windows.jsonl.gz")):
        if any(k in path.name for k in ("normals", "matched", "gcmatched")):
            continue
        n0 = len(records)
        with gzip.open(path, "rt") as fh:
            for line in fh:
                records.append(json.loads(line))
        print(f"  {path.name}: {len(records) - n0:,} positives")
    return records


def load_blocked(var_dir):
    """Every known variant position, so no control sits on or beside one."""
    raw = collections.defaultdict(list)
    total = 0
    for tsv in sorted(Path(var_dir).glob("*_variants.tsv.gz")):
        with gzip.open(tsv, "rt") as fh:
            header = fh.readline().rstrip("\n").split("\t")
            ci, si = header.index("chromosome"), header.index("start")
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                try:
                    raw[parts[ci]].append(int(parts[si]))
                except (ValueError, IndexError):
                    continue
                total += 1
        print(f"  {tsv.name}: {total:,} blocked positions so far")
    return {c: sorted(v) for c, v in raw.items()}


def is_blocked(sorted_positions, pos):
    lo = bisect.bisect_left(sorted_positions, pos - BUFFER)
    return lo < len(sorted_positions) and sorted_positions[lo] <= pos + BUFFER


def open_fasta(path):
    try:
        from pyfaidx import Fasta
    except ImportError:
        raise SystemExit("pyfaidx not installed. Run: pip install pyfaidx")
    print(f"  opening {path}")
    return Fasta(str(path), as_raw=True, sequence_always_upper=True)


def window_seq(fasta, chrom, pos):
    key = chrom if chrom in fasta else chrom.removeprefix("chr")
    if key not in fasta:
        return None
    start = pos - LEFT
    if start < 1:
        return None
    try:
        seq = fasta[key][start - 1:pos + RIGHT]
    except (ValueError, KeyError):
        return None
    seq = seq if isinstance(seq, str) else seq.seq
    if len(seq) != WINDOW or "N" in seq:
        return None
    return seq.upper()


# ─────────────────────────────────────────────────────────────────────────────
#  candidate positions: uniform over the coding bases of one chromosome
# ─────────────────────────────────────────────────────────────────────────────
def coding_sampler(cds_iv, chrom, rng):
    starts, ends = cds_iv[chrom]
    cumulative, running = [], 0
    for s, e in zip(starts, ends):
        running += e - s + 1
        cumulative.append(running)
    total = running

    def draw():
        k = rng.randrange(total)
        j = bisect.bisect_right(cumulative, k)
        return starts[j] + k - (cumulative[j - 1] if j else 0)
    return draw, total


class Profile:
    """The matching key and the raw values behind it."""
    __slots__ = ("edge_bin", "base_bin", "gc", "edge", "n_cds")

    def __init__(self, edge_bin, base_bin, gc, edge, n_cds):
        self.edge_bin, self.base_bin = edge_bin, base_bin
        self.gc, self.edge, self.n_cds = gc, edge, n_cds

    @property
    def key(self):
        return (self.edge_bin, self.base_bin)


def profile_of(iv, chrom, pos, seq):
    edge = gi.edge_distance(iv["cds"], chrom, pos)
    if edge is None:
        return None
    n_cds = gi.bases_in(iv["cds"], chrom, pos - LEFT, pos + RIGHT)
    return Profile(bin_of(edge, EDGE_BINS), bin_of(n_cds, CDS_BASE_BINS),
                   gc_fraction(seq), edge, n_cds)


def control_record(chrom, pos, seq, cand, positive, target):
    return {
        "variant_id": f"{chrom}:{pos}:cds_matched",
        "paired_positive_id": positive.get("variant_id", ""),
        "project": "NORMAL", "case_id": "normal",
        "chromosome": chrom, "start": pos,
        "ref": ".", "alt": ".", "variant_type": "normal_matched",
        "gene": ".", "seq": seq, "label": 0,
        "matched_region": "cds",
        "matched_gc": round(cand.gc, 4),
        "positive_gc": round(target.gc, 4),
        "matched_cds_edge_dist": cand.edge,
        "positive_cds_edge_dist": target.edge,
        "matched_n_cds_bases": cand.n_cds,
        "positive_n_cds_bases": target.n_cds,
    }


# ─────────────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    rng = random.Random(args.seed)
    seq_dir = Path(args.seq_dir)
    out_neg = Path(args.out_neg or seq_dir / "normals_windows_cdsmatched.jsonl.gz")
    out_pos = Path(args.out_pos or seq_dir / "cancer_windows_cdsmatched.jsonl.gz")
    for path in (args.ref, args.gtf):
        if not os.path.exists(path):
            raise SystemExit(f"missing {path}")

    print("loading positives ...")
    positives = load_positives(args.seq_dir)
    print(f"  {len(positives):,} positives total")

    keep_chroms = set(args.chroms.split(",")) if args.chroms else None
    print(f"\nreading {os.path.basename(args.gtf)} ...")
    iv = gi.load(args.gtf, chroms=keep_chroms)

    # ---- restrict to the primary population -------------------------------
    print("\nrestricting to the primary population:")
    kept, seen_sites = [], set()
    dropped = collections.Counter()
    for rec in positives:
        chrom, pos = rec["chromosome"], int(rec["start"])
        if keep_chroms and chrom not in keep_chroms:
            dropped["other chromosome"] += 1
            continue
        if not args.keep_indels and rec.get("variant_type") != "SNP":
            dropped["not a single-nucleotide variant"] += 1
            continue
        if chrom not in iv["cds"] or not gi.contains(iv["cds"], chrom, pos):
            dropped["centre base is not coding"] += 1
            continue
        if not args.keep_duplicate_sites and (chrom, pos) in seen_sites:
            dropped["another sample at the same site"] += 1
            continue
        seen_sites.add((chrom, pos))
        kept.append(rec)
    for reason, n in dropped.most_common():
        print(f"  dropped {n:>8,}  {reason}")
    print(f"  kept    {len(kept):>8,}  distinct coding sites")
    if not kept:
        raise SystemExit("no positives left after filtering")

    print("\nloading blocked variant positions ...")
    blocked = load_blocked(args.var_dir)
    fasta = open_fasta(args.ref)

    # ---- profile the positives -------------------------------------------
    print("\nprofiling positives ...")
    by_chrom = collections.defaultdict(list)
    unusable = 0
    for rec in kept:
        chrom, pos = rec["chromosome"], int(rec["start"])
        seq = rec.get("seq") or window_seq(fasta, chrom, pos)
        prof = profile_of(iv, chrom, pos, seq) if seq and len(seq) == WINDOW else None
        if prof is None:
            unusable += 1
            continue
        by_chrom[chrom].append((rec, prof))
    n_targets = sum(len(v) for v in by_chrom.values())
    if unusable:
        print(f"  skipped {unusable:,} positives with no usable window")
    print(f"  {n_targets:,} positives on {len(by_chrom)} chromosomes")

    # ---- match -------------------------------------------------------------
    print(f"\nmatching: {args.oversample}x pool, up to {args.max_tries} targeted "
          f"draws per positive, GC tolerance {args.gc_tol}")
    matched_pos, matched_neg, matched_profiles = [], [], []
    unmatched = collections.Counter()
    t0 = time.time()
    for chrom in sorted(by_chrom, key=lambda c: -len(by_chrom[c])):
        targets = by_chrom[chrom]
        draw, coding_bases = coding_sampler(iv["cds"], chrom, rng)
        blocked_here = blocked.get(chrom, [])
        taken = []                       # chosen control positions, kept sorted

        def candidate(pos):
            """A usable control at `pos`, or None."""
            if is_blocked(blocked_here, pos):
                return None
            j = bisect.bisect_left(taken, pos)
            if ((j > 0 and pos - taken[j - 1] < args.min_spacing) or
                    (j < len(taken) and taken[j] - pos < args.min_spacing)):
                return None
            seq = window_seq(fasta, chrom, pos)
            if seq is None:
                return None
            prof = profile_of(iv, chrom, pos, seq)
            return None if prof is None else (pos, seq, prof)

        # Phase 1: one shared pool, bucketed by matching key.
        pool = collections.defaultdict(list)
        budget = len(targets) * args.oversample
        for _ in range(budget * 2):
            if sum(len(v) for v in pool.values()) >= budget:
                break
            got = candidate(draw())
            if got is not None:
                pool[got[2].key].append(got)

        n_before = len(matched_neg)
        for rec, target in targets:
            found = None
            bucket = pool.get(target.key, [])
            for k, (pos, seq, cand) in enumerate(bucket):
                if abs(cand.gc - target.gc) <= args.gc_tol:
                    found = bucket.pop(k)
                    break
            # Phase 2: the pool had nothing in this bin. Draw for it directly.
            if found is None:
                for _ in range(args.max_tries):
                    got = candidate(draw())
                    if got is None:
                        continue
                    if got[2].key == target.key and abs(got[2].gc - target.gc) <= args.gc_tol:
                        found = got
                        break
            if found is None:
                unmatched[chrom] += 1
                continue
            pos, seq, cand = found
            bisect.insort(taken, pos)
            matched_pos.append(rec)
            matched_neg.append(control_record(chrom, pos, seq, cand, rec, target))
            matched_profiles.append((target, cand))
        got_here = len(matched_neg) - n_before
        print(f"  {chrom:<6} {len(targets):>7,} positives   {got_here:>7,} matched   "
              f"{unmatched[chrom]:>6,} unmatched   {coding_bases:>10,} coding bases")

    print(f"\n  matched {len(matched_neg):,} of {n_targets:,} positives "
          f"({sum(unmatched.values()):,} unmatched) in {time.time() - t0:.0f}s")
    if not matched_neg:
        raise SystemExit("nothing matched; raise --oversample or --gc_tol")

    # ---- write -------------------------------------------------------------
    for path, records in ((out_pos, matched_pos), (out_neg, matched_neg)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt") as fh:
            for rec in records:
                fh.write(json.dumps(rec) + "\n")
        print(f"  wrote {path}  ({len(records):,} records)")

    # ---- before/after distributions (Professor 1, record 007) --------------
    all_pos = [p for v in by_chrom.values() for _, p in v]
    report = {
        "args": vars(args),
        "n_positives_in_population": n_targets,
        "n_matched_pairs": len(matched_neg),
        "n_unmatched": sum(unmatched.values()),
        "unmatched_by_chromosome": dict(unmatched),
        "distributions": {
            "positives, before matching": summarise(all_pos),
            "positives, matched pairs only": summarise([a for a, _ in matched_profiles]),
            "controls, matched pairs only": summarise([b for _, b in matched_profiles]),
        },
    }
    print_distributions(report["distributions"])
    mismatched = sum(1 for a, b in matched_profiles if a.key != b.key)
    print(f"\n  pairs whose matching bins disagree: {mismatched}  (must be 0)")
    report["pairs_with_mismatched_bins"] = mismatched

    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"  wrote {args.report}")
    print("\n  Every control centre is a coding base, so the coding flag and the")
    print("  distance to the nearest coding base are now constant across classes.")
    print("  Exon membership and gene biotype follow from that. Capture targeting")
    print("  is approximated, and sample-level callability is not addressed at all;")
    print("  both remain stated limitations rather than solved problems.")


def summarise(profiles):
    if not profiles:
        return {}
    edge = [p.edge for p in profiles]
    nb = [p.n_cds for p in profiles]
    gc = [p.gc for p in profiles]
    return {
        "n": len(profiles),
        "cds_edge_dist": {"median": statistics.median(edge),
                          "mean": round(statistics.fmean(edge), 1)},
        "n_cds_bases": {"median": statistics.median(nb),
                        "mean": round(statistics.fmean(nb), 1)},
        "gc": {"median": round(statistics.median(gc), 4),
               "mean": round(statistics.fmean(gc), 4)},
        "edge_bins": dict(sorted(collections.Counter(p.edge_bin for p in profiles).items())),
        "cds_base_bins": dict(sorted(collections.Counter(p.base_bin for p in profiles).items())),
    }


def print_distributions(dist):
    names = [k for k in dist if dist[k]]
    if not names:
        return
    print(f"\n  {'variable':<16}" + "".join(f"{n:>34}" for n in names))
    for key in ("cds_edge_dist", "n_cds_bases", "gc"):
        cells = []
        for n in names:
            v = dist[n].get(key)
            cells.append(f"median {v['median']}, mean {v['mean']}" if v else "-")
        print(f"  {key:<16}" + "".join(f"{c:>34}" for c in cells))
    print(f"  {'rows':<16}" + "".join(f"{dist[n]['n']:>34,}" for n in names))


if __name__ == "__main__":
    main()

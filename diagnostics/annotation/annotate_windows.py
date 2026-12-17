"""
Annotate every window of a split with the full region description.

Output (one row per split row, in the split's own order) extends
`test_region_flags.csv` with everything records 005-008 showed we need:

    idx chrom pos label variant_type variant_id paired_positive_id
    window_start window_end
    in_cds in_exon in_pc_exon in_nc_exon in_utr in_gene in_pc_gene
    dist_cds dist_exon dist_pc_exon
    cds_edge_dist exon_edge_dist
    n_cds_bases n_exon_bases n_pc_exon_bases n_utr_bases
    win_has_cds win_has_exon

`pos` is the 1-based mutation position; the window is the inclusive span
`pos-255 .. pos+256`, the convention Professors 1 and 3 confirmed independently
in record 007 (it is the only one reproducing all four overlap counts).

`dist_*` is 0 inside the feature, otherwise base pairs to its nearest base.
`*_edge_dist` is only defined inside the feature (bases to its nearest edge,
0 meaning `pos` is the edge base) and is written empty outside — inside coding
sequence `dist_cds` is identically 0, so the edge distance is what carries the
positional information there.

Run:
    python diagnostics/annotation/annotate_windows.py --split test
    python diagnostics/annotation/annotate_windows.py --split all
"""
import os
import sys
import csv
import gzip
import json
import argparse
import collections

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import gencode_intervals as gi   # noqa: E402  (needs HERE on sys.path)

DEFAULT_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

ANCHOR = 255          # 0-based index of the mutated base inside the 512 bp window
LEFT, RIGHT = 255, 256

SOURCES = [
    ("sequences/TCGA-BRCA_windows.jsonl.gz", 1),
    ("sequences/TCGA-GBM_windows.jsonl.gz", 1),
    ("sequences/normals_windows_matched.jsonl.gz", 0),
]

COLUMNS = [
    "idx", "chrom", "pos", "label", "variant_type", "variant_id",
    "paired_positive_id", "window_start", "window_end",
    "in_cds", "in_exon", "in_pc_exon", "in_nc_exon", "in_utr", "in_gene",
    "in_pc_gene", "dist_cds", "dist_exon", "dist_pc_exon",
    "cds_edge_dist", "exon_edge_dist",
    "n_cds_bases", "n_exon_bases", "n_pc_exon_bases", "n_utr_bases",
    "win_has_cds", "win_has_exon",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=DEFAULT_ROOT)
    p.add_argument("--split", default="test",
                   help="test, val, train, or all")
    p.add_argument("--gtf", default=None)
    p.add_argument("--out_dir", default=None,
                   help="default: diagnostics/annotation/")
    p.add_argument("--all_chroms", action="store_true",
                   help="parse every chromosome instead of only the split's")
    return p.parse_args()


def read_split(path):
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append((r["sequence"].strip().upper(), int(r["label"]),
                         r.get("chrom", r.get("chromosome", ""))))
    return rows


def map_positions(root, rows):
    """Recover (chrom, pos, variant_type, variant_id, paired_id) by sequence match.

    The split files carry only sequence/label/chrom, so the genome coordinate has
    to come back from the JSONL the windows were cut from. A (sequence, label)
    key is unique in practice; where it is not, rows are filled in file order,
    which is harmless because duplicate sequences share a position.
    """
    want = collections.defaultdict(list)
    for i, (seq, lab, _) in enumerate(rows):
        want[(seq, lab)].append(i)

    found = [None] * len(rows)
    for rel, lab in SOURCES:
        path = os.path.join(root, rel)
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        hits = 0
        with gzip.open(path, "rt") as fh:
            for line in fh:
                d = json.loads(line)
                key = (d["seq"], lab)
                if key not in want:
                    continue
                rec = (d["chromosome"], int(d["start"]),
                       d.get("variant_type", ""), d.get("variant_id", ""),
                       d.get("paired_positive_id", ""))
                for i in want[key]:
                    if found[i] is None:
                        found[i] = rec
                        hits += 1
        print(f"  {rel}: matched {hits:,} rows")

    missing = sum(x is None for x in found)
    if missing:
        raise SystemExit(f"ERROR: {missing} rows could not be mapped to a position")
    bad = sum(1 for f, (_, _, c) in zip(found, rows) if f[0] != c)
    if bad:
        raise SystemExit(f"ERROR: mapped chromosome disagrees with the split on {bad} rows")
    print(f"  all {len(rows):,} rows mapped, chromosomes agree")
    return found


def annotate(iv, chrom, pos):
    lo, hi = pos - LEFT, pos + RIGHT
    row = {"window_start": lo, "window_end": hi}
    for key in ("cds", "exon", "pc_exon", "nc_exon", "utr", "gene", "pc_gene"):
        row[f"in_{key}"] = gi.contains(iv[key], chrom, pos)
    for key in ("cds", "exon", "pc_exon"):
        row[f"dist_{key}"] = gi.distance(iv[key], chrom, pos)
    for key in ("cds", "exon"):
        d = gi.edge_distance(iv[key], chrom, pos)
        row[f"{key}_edge_dist"] = "" if d is None else d
    for key in ("cds", "exon", "pc_exon", "utr"):
        row[f"n_{key}_bases"] = gi.bases_in(iv[key], chrom, lo, hi)
    row["win_has_cds"] = 1 if row["n_cds_bases"] > 0 else 0
    row["win_has_exon"] = 1 if row["n_exon_bases"] > 0 else 0
    return row


def run_split(root, split, gtf, out_dir, all_chroms):
    split_csv = os.path.join(root, "dataset", "splits", f"{split}.csv")
    if not os.path.exists(split_csv):
        raise SystemExit(f"missing {split_csv}")
    print(f"\n=== {split} ===")
    rows = read_split(split_csv)
    print(f"{split}.csv rows: {len(rows):,}")
    found = map_positions(root, rows)

    chroms = None if all_chroms else {f[0] for f in found}
    if chroms is not None:
        print(f"  chromosomes in this split: {len(chroms)}")
    print(f"reading {os.path.basename(gtf)} ...")
    iv = gi.load(gtf, chroms=chroms)

    out_path = os.path.join(out_dir, f"{split}_annotation.csv")
    counts = collections.Counter()
    with open(out_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        for i, ((_, label, _), (chrom, pos, vtype, vid, pid)) in enumerate(zip(rows, found)):
            rec = {"idx": i, "chrom": chrom, "pos": pos, "label": label,
                   "variant_type": vtype, "variant_id": vid,
                   "paired_positive_id": pid}
            rec.update(annotate(iv, chrom, pos))
            w.writerow(rec)
            counts[("n", label)] += 1
            for key in ("in_cds", "in_exon", "in_pc_exon", "in_nc_exon",
                        "in_gene", "win_has_cds", "win_has_exon"):
                counts[(key, label)] += rec[key]

    n_pos, n_neg = counts[("n", 1)], counts[("n", 0)]
    print(f"\nwrote {out_path}")
    print(f"  {n_pos:,} positives / {n_neg:,} negatives\n")
    print(f"  {'feature':<34}{'positives':>12}{'negatives':>12}")
    for key, nice in (("in_cds", "centre in CDS"),
                      ("in_exon", "centre in an exon"),
                      ("in_pc_exon", "centre in a protein-coding exon"),
                      ("in_nc_exon", "centre in a non-coding-gene exon"),
                      ("in_gene", "centre in a gene body"),
                      ("win_has_cds", "any CDS base in the window"),
                      ("win_has_exon", "any exon base in the window")):
        p = 100 * counts[(key, 1)] / n_pos if n_pos else 0
        n = 100 * counts[(key, 0)] / n_neg if n_neg else 0
        print(f"  {nice:<32}{p:>11.2f}%{n:>11.2f}%")
    print(f"\n  window-overlap counts (positives / controls):")
    print(f"    any CDS base  {counts[('win_has_cds', 1)]:>6,} / {counts[('win_has_cds', 0)]:>6,}")
    print(f"    any exon base {counts[('win_has_exon', 1)]:>6,} / {counts[('win_has_exon', 0)]:>6,}")
    return out_path


def main():
    args = parse_args()
    root = os.path.abspath(args.root)
    gtf = args.gtf or os.path.join(root, "diagnostics", "tmp_matching",
                                   "gencode.v46.annotation.gtf.gz")
    if not os.path.exists(gtf):
        raise SystemExit(
            f"GENCODE GTF not found: {gtf}\nDownload it with:\n"
            "  wget https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/"
            "release_46/gencode.v46.annotation.gtf.gz")
    out_dir = args.out_dir or HERE
    os.makedirs(out_dir, exist_ok=True)

    splits = ["test", "val", "train"] if args.split == "all" else [args.split]
    for split in splits:
        run_split(root, split, gtf, out_dir, args.all_chroms)


if __name__ == "__main__":
    main()

"""
Map every test-set window back to its genome position and flag the genomic region
its centre base falls in, using GENCODE annotations.

Writes `test_region_flags.csv` (one row per test window, same order as test.csv):
    idx, chrom, pos, label, variant_type, in_cds, in_exon, in_pc_exon, in_gene

That CSV is small (~1 MB) and is the only thing the Colab evaluation needs, so the
51 MB GENCODE GTF never has to be uploaded or re-parsed there.

Also prints the annotation-only baselines (how well region alone separates the classes).

Run (from anywhere):
    python make_region_flags.py --root /path/to/mamba-main
"""
import os
import sys
import gzip
import json
import csv
import bisect
import argparse
import collections

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=DEFAULT_ROOT,
                   help="project root (the folder holding dataset/, sequences/, diagnostics/)")
    p.add_argument("--gtf", default=None,
                   help="GENCODE GTF(.gz). Default: diagnostics/tmp_matching/gencode.v46.annotation.gtf.gz")
    p.add_argument("--out", default=os.path.join(HERE, "test_region_flags.csv"))
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
#  1. Test windows → genome positions (matched through the stored JSONL records)
# ─────────────────────────────────────────────────────────────────────────────
def map_positions(root):
    test_csv = os.path.join(root, "dataset", "splits", "test.csv")
    rows = []
    with open(test_csv, newline="") as f:
        for r in csv.DictReader(f):
            rows.append((r["sequence"].strip().upper(), int(r["label"]), r.get("chrom", r.get("chromosome", ""))))
    print(f"test.csv rows: {len(rows):,}")

    want = collections.defaultdict(list)
    for i, (seq, lab, _) in enumerate(rows):
        want[(seq, lab)].append(i)

    found = [None] * len(rows)
    sources = [
        ("sequences/TCGA-BRCA_windows.jsonl.gz", 1),
        ("sequences/TCGA-GBM_windows.jsonl.gz", 1),
        ("sequences/normals_windows_matched.jsonl.gz", 0),
    ]
    for rel, lab in sources:
        path = os.path.join(root, rel)
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        n_hit = 0
        with gzip.open(path, "rt") as f:
            for line in f:
                d = json.loads(line)
                key = (d["seq"], lab)
                if key in want:
                    for i in want[key]:
                        if found[i] is None:
                            found[i] = (d["chromosome"], int(d["start"]),
                                        d.get("variant_type", ""))
                            n_hit += 1
        print(f"  {rel}: matched {n_hit:,} test rows")

    missing = sum(x is None for x in found)
    if missing:
        raise SystemExit(f"ERROR: {missing} test rows could not be mapped to a position")
    bad = sum(1 for (f_, (_, _, c)) in zip(found, rows) if f_[0] != c)
    print(f"all {len(rows):,} rows mapped; chromosome disagreements with test.csv: {bad}")
    if bad:
        raise SystemExit("ERROR: mapped chromosome does not match the split file")
    return rows, found


# ─────────────────────────────────────────────────────────────────────────────
#  2. GENCODE intervals
# ─────────────────────────────────────────────────────────────────────────────
def load_intervals(gtf_path):
    print(f"\nreading {os.path.basename(gtf_path)} ...")
    raw = {k: collections.defaultdict(list) for k in ("exon", "CDS", "gene", "pc_exon")}
    with gzip.open(gtf_path, "rt") as f:
        for line in f:
            if line[0] == "#":
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            chrom, feat, start, end, attr = parts[0], parts[2], parts[3], parts[4], parts[8]
            if feat in ("exon", "CDS", "gene"):
                raw[feat][chrom].append((int(start), int(end)))   # 1-based inclusive
                if feat == "exon" and 'gene_type "protein_coding"' in attr:
                    raw["pc_exon"][chrom].append((int(start), int(end)))

    merged = {}
    for name, per_chrom in raw.items():
        out = {}
        for chrom, lst in per_chrom.items():
            lst.sort()
            m = []
            for s, e in lst:
                if m and s <= m[-1][1] + 1:
                    m[-1][1] = max(m[-1][1], e)
                else:
                    m.append([s, e])
            out[chrom] = ([a for a, _ in m], [b for _, b in m])
        merged[name] = out
        print(f"  {name:8s}: {sum(len(v[0]) for v in out.values()):>9,} merged intervals")
    return merged


def contains(merged_one, chrom, pos):
    """Is this 1-based position inside a merged interval?"""
    if chrom not in merged_one:
        return 0
    starts, ends = merged_one[chrom]
    j = bisect.bisect_right(starts, pos) - 1
    return 1 if (j >= 0 and ends[j] >= pos) else 0


# ─────────────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    root = os.path.abspath(args.root)
    gtf = args.gtf or os.path.join(root, "diagnostics", "tmp_matching",
                                   "gencode.v46.annotation.gtf.gz")
    if not os.path.exists(gtf):
        raise SystemExit(
            f"GENCODE GTF not found: {gtf}\n"
            "Download it with:\n"
            "  wget https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/"
            "release_46/gencode.v46.annotation.gtf.gz")

    rows, found = map_positions(root)
    merged = load_intervals(gtf)

    print(f"\nwriting {args.out}")
    n_pos = n_neg = 0
    sums = collections.Counter()
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "chrom", "pos", "label", "variant_type",
                    "in_cds", "in_exon", "in_pc_exon", "in_gene"])
        for i, ((_, label, _), (chrom, pos, vtype)) in enumerate(zip(rows, found)):
            flags = {k: contains(merged[g], chrom, pos) for k, g in
                     (("cds", "CDS"), ("exon", "exon"),
                      ("pc_exon", "pc_exon"), ("gene", "gene"))}
            w.writerow([i, chrom, pos, label, vtype,
                        flags["cds"], flags["exon"], flags["pc_exon"], flags["gene"]])
            if label == 1:
                n_pos += 1
            else:
                n_neg += 1
            for k, v in flags.items():
                sums[(k, label)] += v

    print(f"  {n_pos:,} positives / {n_neg:,} negatives\n")
    print(f"{'region of the centre base':<34}{'positives':>12}{'negatives':>12}")
    for k, nice in (("exon", "in an exon"), ("cds", "in coding sequence (CDS)"),
                    ("pc_exon", "in a protein-coding exon"), ("gene", "in a gene body")):
        print(f"  {nice:<32}{100*sums[(k,1)]/n_pos:>11.2f}%{100*sums[(k,0)]/n_neg:>11.2f}%")
    print("\nAUROC of these flags alone is reported by eval_region_strata.py "
          "(it reads this CSV).")


if __name__ == "__main__":
    main()

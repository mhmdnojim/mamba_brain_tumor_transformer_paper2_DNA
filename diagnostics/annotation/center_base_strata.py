"""
Does a model separate cases from controls that share the mutated base?

Record 010 (Professor 1) grouped the coding-centred test windows by the base at
0-based index 255 and showed that Basset-small still ranks cases above controls
inside every group -- which a predictor using the centre base alone cannot do,
since it ties every pair in a group. Record 010 also notes, correctly, that those
estimates have 54-87 controls per group and no intervals.

This script supplies the intervals, and adds the pooled version of the same
question: the AUROC *conditional on the centre base*, where a positive is only
ever compared with a control carrying the same centre letter. That single number
is what decides whether "centre composition explains the within-coding gain",
which is the claim record 010 is answering.

Estimator: the group's 1 Mb paired genomic-block bootstrap, with the stratified
pairing added to `diagnostics/stats/paired_bootstrap.py`. Centre G/C is included
as a control: inside the strata it must come out exactly 0.5000, which is how the
stratification itself is checked.

Every model whose `<name>_test_probs.npy` is present in the probs directory is
included, so this fills in by itself once the Colab run lands the other four.

Run:
    python diagnostics/annotation/center_base_strata.py
    python diagnostics/annotation/center_base_strata.py --draws 5000 --seed 42
"""
import os
import csv
import sys
import json
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "diagnostics", "stats"))
from paired_bootstrap import block_bootstrap          # noqa: E402

ANCHOR = 255
KNOWN = ["annotation_baseline", "basset_small", "basset_full",
         "mamba", "hyena", "caduceus", "hybrid"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=ROOT)
    p.add_argument("--probs", default=None,
                   help="directory holding <model>_test_probs.npy (default: reports/)")
    p.add_argument("--annotation", default=None,
                   help="default: diagnostics/annotation/test_annotation.csv")
    p.add_argument("--split", default=None,
                   help="default: dataset/splits/test.csv")
    p.add_argument("--draws", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=None,
                   help="default: reports/center_base_strata.json")
    return p.parse_args()


def auroc(pos, neg):
    order = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((order + 0.5 * ties) / (len(pos) * len(neg)))


def main():
    a = parse_args()
    probs_dir = a.probs or os.path.join(a.root, "reports")
    ann_path = a.annotation or os.path.join(a.root, "diagnostics", "annotation",
                                            "test_annotation.csv")
    split_path = a.split or os.path.join(a.root, "dataset", "splits", "test.csv")
    out_path = a.out or os.path.join(a.root, "reports", "center_base_strata.json")

    csv.field_size_limit(10_000_000)
    with open(ann_path, newline="") as fh:
        ann = list(csv.DictReader(fh))
    with open(split_path, newline="") as fh:
        split = list(csv.DictReader(fh))
    if len(ann) != len(split):
        raise SystemExit(f"{len(ann)} annotation rows vs {len(split)} split rows")
    for i, (x, s) in enumerate(zip(ann, split)):
        if int(x["label"]) != int(s["label"]):
            raise SystemExit(f"label disagreement at row {i}; the annotation table "
                             "must be in the split's own order")

    y = np.array([int(r["label"]) for r in ann], dtype=bool)
    in_cds = np.array([int(r["in_cds"]) for r in ann], dtype=bool)
    chrom = np.array([r["chrom"] for r in ann])
    pos = np.array([int(r["pos"]) for r in ann])
    centre = np.array([s["sequence"].strip().upper()[ANCHOR] for s in split])

    scores = {}
    for name in KNOWN:
        path = os.path.join(probs_dir, f"{name}_test_probs.npy")
        if os.path.exists(path):
            arr = np.load(path)
            if len(arr) != len(y):
                raise SystemExit(f"{path}: {len(arr)} rows, expected {len(y)}")
            scores[name] = arr.astype(float)
    if not scores:
        raise SystemExit(f"no <model>_test_probs.npy found in {probs_dir}")
    scores["centre_GC"] = np.isin(centre, ("G", "C")).astype(float)
    print("scores:", ", ".join(scores))

    m = in_cds
    print(f"\ncoding-centred rows: {int((y & m).sum()):,} cases, "
          f"{int((~y & m).sum()):,} controls")
    print(f"{'base':<6}{'cases':>8}{'controls':>10}  " +
          "  ".join(f"{k:>19}" for k in scores))
    per_base = {}
    for b in "ACGT":
        sel = m & (centre == b)
        p_sel, n_sel = y & sel, ~y & sel
        row = {k: auroc(s[p_sel], s[n_sel]) for k, s in scores.items()}
        per_base[b] = {"cases": int(p_sel.sum()), "controls": int(n_sel.sum()),
                       "auroc": row}
        print(f"{b:<6}{int(p_sel.sum()):>8}{int(n_sel.sum()):>10}  " +
              "  ".join(f"{row[k]:>19.4f}" for k in scores))

    diffs = [(k, "annotation_baseline") for k in scores
             if k not in ("annotation_baseline",)]
    diffs += [(k, "centre_GC") for k in scores if k not in ("centre_GC",)]

    print("\n--- pooled over the four centre bases, pairs matched on the centre "
          "base ---")
    pooled = block_bootstrap(
        y[m], {k: s[m] for k, s in scores.items()}, chrom[m], pos[m],
        draws=a.draws, seed=a.seed, differences=diffs, strata=centre[m])

    print("\n--- unstratified, the same rows, for comparison ---")
    plain = block_bootstrap(
        y[m], {k: s[m] for k, s in scores.items()}, chrom[m], pos[m],
        draws=a.draws, seed=a.seed, differences=diffs)

    by_base = {}
    for b in "ACGT":
        sel = m & (centre == b)
        print(f"\n--- centre base {b} only ({int((y & sel).sum())} cases, "
              f"{int((~y & sel).sum())} controls) ---")
        by_base[b] = block_bootstrap(
            y[sel], {k: s[sel] for k, s in scores.items()}, chrom[sel], pos[sel],
            draws=a.draws, seed=a.seed, differences=diffs)

    gc = pooled["values"].get("centre_GC", {}).get("estimate")
    print(f"\nstratification check: centre G/C pooled within strata = {gc} "
          f"(must be 0.5)")

    result = {"rows": {"cases": int((y & m).sum()),
                       "controls": int((~y & m).sum())},
              "per_base_point_estimates": per_base,
              "pooled_within_centre_base": pooled,
              "unstratified_same_rows": plain,
              "by_centre_base": by_base}
    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()

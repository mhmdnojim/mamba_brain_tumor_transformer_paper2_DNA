"""
An annotation-only model: how much of each network's score is region bookkeeping?

Records 001-008 compared the networks against *single, hand-signed* annotation
features (the coding flag, the exon-base count). Record 007 (Professor 1) showed
why that is not enough: inside the no-coding stratum the exon-base count scores
0.2763 in one direction and 0.7237 in the other, so the comparison depends on a
sign chosen after seeing the answer.

This script removes that freedom. It fits a model on annotation features alone
-- no sequence at all -- on the *training* chromosomes, picks between candidates
on validation, and scores the test set once. A network that cannot beat it has
not been shown to read DNA; a network that beats it has beaten the best
bookkeeping we can do with the same annotations.

Needs `annotate_windows.py --split all` to have been run first.

Run:
    python diagnostics/annotation/annotation_baseline.py
    python diagnostics/annotation/annotation_baseline.py --bootstrap
"""
import os
import csv
import json
import time
import hashlib
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

# Annotation columns used as features. No sequence, no composition, no position.
FLAG_COLS = ["in_cds", "in_exon", "in_pc_exon", "in_nc_exon", "in_utr",
             "in_gene", "in_pc_gene", "win_has_cds", "win_has_exon"]
COUNT_COLS = ["n_cds_bases", "n_exon_bases", "n_pc_exon_bases", "n_utr_bases"]
DIST_COLS = ["dist_cds", "dist_exon", "dist_pc_exon"]
EDGE_COLS = ["cds_edge_dist", "exon_edge_dist"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--annot_dir", default=HERE)
    p.add_argument("--probs_dir", default=os.path.join(ROOT, "reports"))
    p.add_argument("--out", default=os.path.join(ROOT, "reports",
                                                 "annotation_baseline_results.json"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bootstrap", action="store_true",
                   help="paired 1 Mb block bootstrap against the Basset scores")
    p.add_argument("--draws", type=int, default=5000)
    return p.parse_args()


def read_annotation(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"empty {path}")
    return rows


def features(rows):
    """Annotation columns -> float matrix, plus the column names."""
    names, cols = [], []
    for key in FLAG_COLS:
        names.append(key)
        cols.append([float(r[key]) for r in rows])
    for key in COUNT_COLS:
        names.append(key)
        cols.append([float(r[key]) for r in rows])
    for key in DIST_COLS:
        # Distances span 0 to tens of megabases; log makes them comparable.
        names.append(f"log1p_{key}")
        cols.append([np.log1p(float(r[key])) for r in rows])
    for key in EDGE_COLS:
        # Only defined inside the feature. Encode as (inside?, log1p(distance)),
        # so "outside" is its own state rather than a fabricated distance.
        names.append(f"has_{key}")
        cols.append([1.0 if r[key] != "" else 0.0 for r in rows])
        names.append(f"log1p_{key}")
        cols.append([np.log1p(float(r[key])) if r[key] != "" else 0.0 for r in rows])
    return np.asarray(cols, dtype=np.float64).T, names


def labels(rows):
    return np.asarray([int(r["label"]) for r in rows])


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def strata(rows):
    """The populations records 005-008 argued over, by name."""
    y = labels(rows)
    in_cds = np.asarray([int(r["in_cds"]) for r in rows]) == 1
    in_exon = np.asarray([int(r["in_exon"]) for r in rows]) == 1
    win_cds = np.asarray([int(r["win_has_cds"]) for r in rows]) == 1
    out = {
        "full test": np.ones(len(rows), bool),
        "centre in CDS": in_cds,
        "centre in an exon": in_exon,
        "centre outside CDS": ~in_cds,
        "no CDS base in window": ~win_cds,
        "no CDS in window, centre in exon": (~win_cds) & in_exon,
        "no CDS in window, centre not in exon": (~win_cds) & (~in_exon),
    }
    return y, {k: v for k, v in out.items() if len(np.unique(y[v])) > 1}


def fit_models(xtr, ytr, xva, yva, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    candidates = {
        "logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, C=1.0, random_state=seed)),
        "gradient boosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
            early_stopping=False, random_state=seed),
    }
    fitted = {}
    for name, model in candidates.items():
        t0 = time.time()
        model.fit(xtr, ytr)
        val = auc(yva, model.predict_proba(xva)[:, 1])
        print(f"  {name:<20} val AUROC {val:.4f}   ({time.time() - t0:.1f}s)")
        fitted[name] = (model, val)
    return fitted


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    args = parse_args()
    paths = {s: os.path.join(args.annot_dir, f"{s}_annotation.csv")
             for s in ("train", "val", "test")}
    for s, p in paths.items():
        if not os.path.exists(p):
            raise SystemExit(
                f"missing {p}\nGenerate it first:\n"
                f"  python {os.path.join(HERE, 'annotate_windows.py')} --split all")

    print("reading annotation tables ...")
    data = {s: read_annotation(p) for s, p in paths.items()}
    for s, rows in data.items():
        y = labels(rows)
        print(f"  {s:<6} {len(rows):>8,} rows   {int(y.sum()):>7,} positives / "
              f"{int((1 - y).sum()):>7,} controls")

    xtr, names = features(data["train"])
    xva, _ = features(data["val"])
    xte, _ = features(data["test"])
    print(f"\n{len(names)} annotation features, no sequence:\n  " + ", ".join(names))

    print("\nfitting on the training chromosomes, selecting on validation:")
    fitted = fit_models(xtr, labels(data["train"]), xva, labels(data["val"]), args.seed)
    best_name = max(fitted, key=lambda k: fitted[k][1])
    best_model = fitted[best_name][0]
    print(f"  selected: {best_name}")

    yte, masks = strata(data["test"])
    scores = {f"annotation only ({best_name})": best_model.predict_proba(xte)[:, 1]}

    # Frozen network scores, where they exist, in the same row order.
    for name, rel in (("Basset-small", "basset_small_test_probs.npy"),
                      ("Basset-full", "basset_full_test_probs.npy"),
                      ("Mamba", "mamba_test_probs.npy"),
                      ("HyenaDNA", "hyena_test_probs.npy"),
                      ("Caduceus-PS", "caduceus_test_probs.npy"),
                      ("Hybrid", "hybrid_test_probs.npy")):
        path = os.path.join(args.probs_dir, rel)
        if not os.path.exists(path):
            continue
        arr = np.load(path, allow_pickle=False)
        if arr.shape != yte.shape:
            print(f"  ignoring {rel}: {arr.shape} rows, expected {yte.shape}")
            continue
        scores[name] = arr

    # Single hand-signed features, for contrast with the fitted model.
    ne = np.asarray([float(r["n_exon_bases"]) for r in data["test"]])
    scores["exon-base count"] = ne
    scores["coding flag"] = np.asarray([float(r["in_cds"]) for r in data["test"]])

    width = max(len(k) for k in scores)
    print("\n" + "=" * (width + 14 + 11 * 2))
    print("  TEST AUROC BY POPULATION")
    print("=" * (width + 14 + 11 * 2))
    results = {"selected_model": best_name,
               "val_auroc": {k: round(v[1], 4) for k, v in fitted.items()},
               "features": names, "strata": {}}
    for label, mask in masks.items():
        n_pos, n_neg = int(yte[mask].sum()), int((1 - yte[mask]).sum())
        print(f"\n  {label}  ({n_pos:,} positives / {n_neg:,} controls)")
        entry = {"n_pos": n_pos, "n_neg": n_neg, "auroc": {}}
        for name, s in scores.items():
            a = auc(yte[mask], s[mask])
            entry["auroc"][name] = round(a, 4)
            print(f"    {name:<{width}}  {a:.4f}")
        results["strata"][label] = entry

    out_npy = os.path.join(args.probs_dir, "annotation_baseline_test_probs.npy")
    os.makedirs(args.probs_dir, exist_ok=True)
    np.save(out_npy, scores[f"annotation only ({best_name})"])
    try:
        results["probs_npy"] = os.path.relpath(out_npy, ROOT)
    except ValueError:   # --probs_dir on another Windows drive
        results["probs_npy"] = out_npy
    results["annotation_csv_sha256"] = {s: sha256(p) for s, p in paths.items()}
    print(f"\n  saved {out_npy}")

    if args.bootstrap:
        run_bootstrap(data["test"], yte, masks, scores, args, results)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"  saved {args.out}")
    print("\n  Fitted on the training chromosomes only, so the comparison gives the")
    print("  annotation side no information the networks did not also have.")
    print("  These are location-sampling intervals for fixed scores on two held-out")
    print("  chromosomes; they are not training-seed or new-cohort uncertainty.")


def run_bootstrap(rows, yte, masks, scores, args, results):
    import sys
    stats_dir = os.path.join(ROOT, "diagnostics", "stats")
    if stats_dir not in sys.path:
        sys.path.insert(0, stats_dir)
    from paired_bootstrap import block_bootstrap

    chrom = np.asarray([r["chrom"] for r in rows])
    pos = np.asarray([int(r["pos"]) for r in rows])
    results["bootstrap"] = {}
    for label in ("no CDS in window, centre in exon", "no CDS base in window",
                  "centre in CDS"):
        mask = masks.get(label)
        if mask is None:
            continue
        sub = {k: v[mask] for k, v in scores.items()}
        print(f"\n  paired 1 Mb block bootstrap -- {label}")
        table = block_bootstrap(yte[mask].astype(bool), sub, chrom[mask], pos[mask],
                                draws=args.draws, seed=args.seed,
                                differences=[(n, f"annotation only ({results['selected_model']})")
                                             for n in sub
                                             if not n.startswith("annotation only")])
        results["bootstrap"][label] = table


if __name__ == "__main__":
    main()

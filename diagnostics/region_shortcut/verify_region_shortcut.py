"""Independent check of the claim: test positives sit in exons/CDS, negatives mostly don't,
and a coding-region flag alone reaches AUROC ~0.9687.

Usage: python verify_region_shortcut.py <project_root>
"""
import sys, os, gzip, json, bisect, collections
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

root = sys.argv[1]
gtf = os.path.join(root, "diagnostics/tmp_matching/gencode.v46.annotation.gtf.gz")

# ---------- 1. map every test row back to its genome position ----------
test = pd.read_csv(os.path.join(root, "dataset/splits/test.csv"))
print("test rows:", len(test), "label counts:", test.label.value_counts().to_dict())
want = {}
for i, (s, l) in enumerate(zip(test.sequence, test.label)):
    want.setdefault((s, int(l)), []).append(i)

pos = [None] * len(test)
src = [("sequences/TCGA-BRCA_windows.jsonl.gz", 1),
       ("sequences/TCGA-GBM_windows.jsonl.gz", 1),
       ("sequences/normals_windows_matched.jsonl.gz", 0)]
for path, lab in src:
    for line in gzip.open(os.path.join(root, path), "rt"):
        d = json.loads(line)
        key = (d["seq"], lab)
        if key in want:
            for i in want[key]:
                if pos[i] is None:
                    pos[i] = (d["chromosome"], int(d["start"]), d.get("variant_type"))
missing = sum(p is None for p in pos)
print("rows mapped to a genome position:", len(test) - missing, "missing:", missing)
chrom_ok = sum(p is not None and p[0] == c for p, c in zip(pos, test.chrom))
print("mapped chromosome agrees with CSV chrom:", chrom_ok)

# ---------- 2. GENCODE intervals ----------
iv = {k: collections.defaultdict(list) for k in ("exon", "CDS", "gene")}
pc_exon = collections.defaultdict(list)
with gzip.open(gtf, "rt") as f:
    for line in f:
        if line[0] == "#":
            continue
        c, _, feat, s, e, _, _, _, attr = line.rstrip("\n").split("\t")
        if feat in iv:
            iv[feat][c].append((int(s), int(e)))          # 1-based inclusive
            if feat == "exon" and 'gene_type "protein_coding"' in attr:
                pc_exon[c].append((int(s), int(e)))
iv["exon_of_protein_coding_gene"] = pc_exon

def merge(d):
    out = {}
    for c, lst in d.items():
        lst.sort(); m = []
        for s, e in lst:
            if m and s <= m[-1][1] + 1:
                m[-1][1] = max(m[-1][1], e)
            else:
                m.append([s, e])
        out[c] = ([a for a, _ in m], [b for _, b in m])
    return out
merged = {k: merge(v) for k, v in iv.items()}

def point_in(m, c, p):
    if c not in m: return False
    S, E = m[c]; j = bisect.bisect_right(S, p) - 1
    return j >= 0 and E[j] >= p

def window_overlaps(m, c, p):
    a, b = p - 255, p + 256
    if c not in m: return False
    S, E = m[c]; j = bisect.bisect_right(S, b) - 1
    return j >= 0 and E[j] >= a

# ---------- 3. features, rates, AUROC ----------
y = test.label.values
rows = []
for name in ("exon", "CDS", "exon_of_protein_coding_gene", "gene"):
    m = merged[name]
    centre = np.array([point_in(m, c, p) for c, p, _ in pos], dtype=float)
    anyov = np.array([window_overlaps(m, c, p) for c, p, _ in pos], dtype=float)
    for kind, x in (("centre base in", centre), ("window overlaps", anyov)):
        rows.append((f"{kind} {name}", x[y == 1].mean(), x[y == 0].mean(), roc_auc_score(y, x)))
print("\n%-45s %9s %9s %8s" % ("feature", "pos %", "neg %", "AUROC"))
for n, a, b, u in rows:
    print("%-45s %8.2f%% %8.2f%% %8.4f" % (n, 100 * a, 100 * b, u))

# combined simple score, per chromosome
cds = np.array([point_in(merged["CDS"], c, p) for c, p, _ in pos], dtype=float)
exn = np.array([point_in(merged["exon"], c, p) for c, p, _ in pos], dtype=float)
gen = np.array([point_in(merged["gene"], c, p) for c, p, _ in pos], dtype=float)
score = 4 * cds + 2 * exn + gen
print("\ncombined annotation score (CDS>exon>gene) AUROC: %.4f" % roc_auc_score(y, score))
for ch in ("chr19", "chr22"):
    k = (test.chrom == ch).values
    print(f"  {ch}: CDS-flag AUROC {roc_auc_score(y[k], cds[k]):.4f}   combined {roc_auc_score(y[k], score[k]):.4f}")

# what is left once region is controlled for
print("\ncounts by CDS flag:")
for f in (1, 0):
    k = cds == f
    print(f"  centre in CDS={f}: positives {int((y[k]==1).sum())}, negatives {int((y[k]==0).sum())}")
vt = collections.Counter(p[2] for p, l in zip(pos, y) if l == 1)
print("positive variant types in test:", dict(vt))

np.save(os.path.join(os.path.dirname(__file__), "test_region_flags.npy"),
        np.stack([y, cds, exn, gen]))

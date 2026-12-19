"""
Does each trained model rely on the genomic-region shortcut?

Test positives sit almost entirely in protein-coding DNA (CDS 97.4%) while matched
negatives do not (3.7%), so "is this coding DNA?" alone scores AUROC 0.9687 — higher
than every trained model. This script measures how much of each model's performance
survives when that cue is removed, by scoring the test set and then computing AUROC
*inside* region strata (where both classes share the same region).

Two stages, both run by default:

  1. SCORE    build each model from its checkpoint, score dataset/splits/test.csv,
              save probabilities to reports/<model>_test_probs.npy  (needs a GPU for
              Mamba / HyenaDNA / Caduceus / Hybrid; Basset runs on CPU)
  2. ANALYSE  use only predictions from this run plus test_region_flags.csv and report
              full-test vs within-stratum AUROC; writes reports/region_shortcut_results.json

Stage 2 needs only numpy + sklearn, so once the .npy files exist the analysis can be
re-run anywhere, including this laptop.

Typical use in Colab:
    python diagnostics/region_shortcut/eval_region_strata.py \
        --root /content/work \
        --hyena_dir /content/work/hyena-dna-lib \
        --caduceus_dir /content/work/caduceus-lib \
        --ckpt_dir /content/drive/MyDrive/Mamba-DNA-1

Analysis only (no GPU, no model loading). Use only with arrays known to match
the exact test row order and model. Legacy .npy files lack this metadata.
    python diagnostics/region_shortcut/eval_region_strata.py --no-score

Scoring always recomputes probabilities. Use --overwrite to replace saved arrays.
Point --script_<model> at the script that trained the checkpoint. Strict loading
checks the weights but cannot detect every change in model behavior or token IDs.
"""
import csv
import os
import re
import sys
import json
import time
import hashlib
import argparse
import importlib.util

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FLAGS_CSV = os.path.join(HERE, "test_region_flags.csv")

# model name -> (training script, default checkpoint folder)
MODELS = {
    "basset_small": ("basset/train_basset.py",     "checkpoints_basset_small"),
    "basset_full":  ("basset/train_basset.py",     "checkpoints_basset_full"),
    "mamba":        ("train.py",                   "checkpoints_matched"),
    "hyena":        ("hyena-dna/train_hyena.py",   "checkpoints_hyena"),
    "caduceus":     ("caduceus/train_caduceus.py", "checkpoints_caduceus"),
    "hybrid":       ("hybrid/train_hybrid.py",     "checkpoints_hybrid"),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=DEFAULT_ROOT, help="project root")
    p.add_argument("--split", default="test",
                   help="which split to score: test (default) or val")
    p.add_argument("--ckpt_dir", default=None,
                   help="where the checkpoints_* folders live (default: --root)")
    p.add_argument("--models", default="all",
                   help="comma-separated subset of: " + ", ".join(MODELS))
    p.add_argument("--score", dest="score", action="store_true", default=True)
    p.add_argument("--no-score", dest="score", action="store_false",
                   help="skip model scoring, analyse existing *_test_probs.npy only")
    p.add_argument("--probs_dir", default=None, help="default: <root>/reports")
    p.add_argument("--out", default=None,
                   help="default: <root>/reports/region_shortcut_results.json")
    p.add_argument("--flags", default=FLAGS_CSV)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--device", default=None)
    p.add_argument("--hyena_dir", default="/content/work/hyena-dna-lib")
    p.add_argument("--caduceus_dir", default="/content/work/caduceus-lib")
    p.add_argument("--overwrite", action="store_true",
                   help="replace existing .npy files with fresh scores")
    p.add_argument("--allow_step_mismatch", action="store_true",
                   help="score anyway when a checkpoint's filename and its stored "
                        "step disagree; the disagreement is recorded in the manifest")
    p.add_argument("--caduceus_tokenizer", default="auto",
                   choices=("auto", "script", "character"),
                   help="auto: use the character tokenizer when the checkpoint's "
                        "embedding is wider than the script's vocabulary")
    p.add_argument("--expect", default=None,
                   help="comma-separated model=auroc pairs to verify, e.g. "
                        "hyena=0.9683,mamba=0.9479")
    for m in MODELS:
        p.add_argument(f"--ckpt_{m}", default=None, help=f"explicit checkpoint for {m}")
        p.add_argument(f"--script_{m}", default=None, help=f"explicit training script for {m}")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
#  helpers
# ─────────────────────────────────────────────────────────────────────────────
def load_module(path, name):
    """Import a training script by file path (folder names contain hyphens)."""
    folder = os.path.dirname(path)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def find_ckpt(folder, override=None):
    """Prefer an explicitly named best_val_step*_auc*.pt (highest AUC), else best_val.pt."""
    if override:
        return override
    if not os.path.isdir(folder):
        return None
    named = [f for f in os.listdir(folder)
             if f.startswith("best_val_step") and f.endswith(".pt")]
    if named:
        def auc_of(f):
            try:
                return float(f.split("_auc")[1].rsplit(".pt", 1)[0])
            except (IndexError, ValueError):
                return -1.0
        return os.path.join(folder, max(named, key=auc_of))
    plain = os.path.join(folder, "best_val.pt")
    return plain if os.path.exists(plain) else None


def ckpt_args(ckpt):
    a = ckpt.get("args", ckpt.get("config", {}))
    return vars(a) if hasattr(a, "__dict__") else dict(a or {})


def check_step(path, ckpt, allow=False):
    """Returns a description of a filename/step disagreement, or None.

    `checkpoints_hybrid/best_val_step33000_auc0.9690.pt` is byte-identical to
    `best_val.pt` and stores step 25000, so the name is wrong rather than the
    weights. Recording the disagreement is more useful than refusing outright,
    but it stays an error unless it is explicitly allowed.
    """
    match = re.search(r"(?:^|_)step_?(\d+)(?:_|\.pt$)", os.path.basename(path))
    if not match or ckpt.get("step") == int(match[1]):
        return None
    note = f"filename says step {match[1]}, checkpoint says {ckpt.get('step')}"
    if not allow:
        raise ValueError(note + " (pass --allow_step_mismatch to score it anyway)")
    return note


def check_probs(probs, labels):
    if (not isinstance(probs, np.ndarray) or probs.shape != labels.shape
            or probs.dtype.kind not in "iuf" or not np.isfinite(probs).all()
            or np.any((probs < 0) | (probs > 1))):
        raise ValueError(f"expected {len(labels)} finite probabilities in [0, 1]")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digest_array(arr):
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float64).tobytes()).hexdigest()


def manifest_path(npy_path):
    return npy_path[:-4] + "_manifest.json"


def write_manifest(npy_path, entry):
    with open(manifest_path(npy_path), "w") as fh:
        json.dump(entry, fh, indent=2)


def verify_manifest(npy_path, probs, split_csv):
    """Check a saved array against its manifest. Returns (ok, message)."""
    path = manifest_path(npy_path)
    if not os.path.exists(path):
        return False, "no manifest; provenance unknown"
    try:
        with open(path) as fh:
            m = json.load(fh)
    except (OSError, ValueError) as exc:
        return False, f"unreadable manifest: {exc}"
    if m.get("probs_sha256") != digest_array(probs):
        return False, "the array does not match its manifest"
    if os.path.exists(split_csv) and m.get("split_sha256") != sha256(split_csv):
        return False, f"the manifest was written against a different {os.path.basename(split_csv)}"
    return True, (f"checkpoint {m.get('checkpoint')} step {m.get('step')}, "
                  f"{m.get('n_parameters', 0) / 1e6:.2f}M parameters")


def embedding_rows(state_dict):
    """Vocabulary size baked into the checkpoint, so a wrong tokenizer is caught."""
    for k, v in state_dict.items():
        if v.ndim == 2 and ("embed" in k.lower() or "word_emb" in k.lower()):
            return v.shape[0]
    return None


class CharacterTokenizer:
    """The HyenaDNA / Caduceus character vocabulary, recovered from a checkpoint.

    `checkpoints_caduceus/best_val.pt` has a 16-row embedding and stores
    `complement_map = [0,1,2,3,4,5,6,10,9,8,7,11,12,13,14,15]`. That map is
    self-consistent under exactly this layout: A=7 maps to T=10, C=8 maps to
    G=9, N=6 maps to itself, and every special and padding id maps to itself.

    The map proves the pairing {A,T} and {C,G}; it cannot by itself distinguish
    A=7,T=10 from A=10,T=7. This layout is the one the Caduceus and HyenaDNA
    code uses, and `--expect caduceus=0.9624` checks it empirically: a swapped
    assignment would not reproduce the published score.
    """
    vocab = {"[BOS]": 0, "[UNK]": 1, "[SEP]": 2, "[PAD]": 3, "[CLS]": 4,
             "[MASK]": 5, "N": 6, "A": 7, "C": 8, "G": 9, "T": 10}
    vocab_size = 16
    complement_map = [0, 1, 2, 3, 4, 5, 6, 10, 9, 8, 7, 11, 12, 13, 14, 15]

    def encode(self, seq, max_length=None):
        if max_length is not None and len(seq) != max_length:
            raise ValueError("Expected full-length character windows")
        unk = self.vocab["[UNK]"]
        return [self.vocab.get(c, unk) for c in seq.upper()]

    def __call__(self, seq):
        return self.encode(seq)

    @classmethod
    def verify(cls, state_dict):
        """Check the stored complement map against this layout. Returns a note."""
        for key, value in state_dict.items():
            if "complement_map" not in key:
                continue
            stored = [int(v) for v in value.tolist()]
            if stored != cls.complement_map:
                raise RuntimeError(
                    f"{key} is {stored}, but this tokenizer implies "
                    f"{cls.complement_map}. The checkpoint used a different "
                    "vocabulary; pass --script_caduceus with the trainer that "
                    "produced it.")
            return f"complement_map matches the character vocabulary ({stored})"
        return "no complement map in the checkpoint to check against"


def check_vocab(name, state_dict, tokenizer_vocab):
    rows = embedding_rows(state_dict)
    if rows is not None and tokenizer_vocab is not None and rows != tokenizer_vocab:
        raise RuntimeError(
            f"{name}: the checkpoint's embedding has {rows} rows but this script's "
            f"tokenizer has {tokenizer_vocab}. The checkpoint was trained with a "
            f"different tokenizer, so scoring it here would feed the model wrong token "
            f"ids. Pass --script_{name} <path to the version that trained it>.")


# ─────────────────────────────────────────────────────────────────────────────
#  model builders — each returns (model, dataset, tokenizer_vocab_or_None)
# ─────────────────────────────────────────────────────────────────────────────
def build_basset(args, root, ckpt, test_csv, variant_dir):
    path = args.__dict__[f"script_{variant_dir}"] or os.path.join(root, "basset/train_basset.py")
    mod = load_module(path, "rs_train_basset")
    a = ckpt_args(ckpt)
    variant = a.get("variant", "small" if variant_dir.endswith("small") else "full")
    model = mod.Basset(variant=variant,
                       seq_len=a.get("seq_len", 512),
                       num_classes=a.get("num_classes", 2),
                       dropout=a.get("dropout", 0.3))
    return model, mod.BassetDataset(test_csv, a.get("seq_len", 512)), None


def build_mamba(args, root, ckpt, test_csv, _):
    path = args.script_mamba or os.path.join(root, "train.py")
    mod = load_module(path, "rs_train_mamba")
    cfg = ckpt.get("config")
    if cfg is None:
        raise RuntimeError("mamba: checkpoint has no 'config' entry")
    model = mod.MambaCancerClassifier(cfg)
    tok = mod.DNATokenizer()
    seq_len = getattr(cfg, "seq_len", 512)
    return model, mod.CancerGeneDataset(test_csv, tok, seq_len), tok.vocab_size


def build_hyena(args, root, ckpt, test_csv, _):
    path = args.script_hyena or os.path.join(root, "hyena-dna/train_hyena.py")
    mod = load_module(path, "rs_train_hyena")
    a = ckpt_args(ckpt)
    HyenaOperator = mod._load_hyena_operator(args.hyena_dir)
    tok = mod.DNATokenizer()
    model = mod.HyenaClassifier(
        HyenaOperator,
        vocab_size=tok.vocab_size,
        d_model=a.get("d_model", 256), n_layer=a.get("n_layer", 4),
        l_max=a.get("seq_len", 512), num_classes=a.get("num_classes", 2),
        order=a.get("order", 2), filter_order=a.get("filter_order", 128),
        mlp_ratio=a.get("mlp_ratio", 4), dropout=a.get("dropout", 0.1))
    return model, mod.HyenaDataset(test_csv, tok, a.get("seq_len", 512)), tok.vocab_size


def build_caduceus(args, root, ckpt, test_csv, _):
    path = args.script_caduceus or os.path.join(root, "caduceus/train_caduceus.py")
    mod = load_module(path, "rs_train_caduceus")
    a = ckpt_args(ckpt)
    CaduceusConfig, Caduceus = mod._load_caduceus(args.caduceus_dir)
    tok = mod.DNATokenizer()
    rows = embedding_rows(ckpt["model"])
    if args.caduceus_tokenizer == "character" or (
            args.caduceus_tokenizer == "auto" and rows == CharacterTokenizer.vocab_size
            and getattr(tok, "vocab_size", None) != rows):
        print(f"         checkpoint embedding has {rows} rows, the script's tokenizer "
              f"has {getattr(tok, 'vocab_size', None)};")
        print(f"         {CharacterTokenizer.verify(ckpt['model'])}")
        print("         using the recovered character vocabulary")
        tok = CharacterTokenizer()
    if "score.weight" in ckpt["model"] and "caduceus.backbone.embeddings.word_embeddings.embedding.weight" in ckpt["model"]:
        from caduceus.modeling_caduceus import CaduceusForSequenceClassification
        cfg = CaduceusConfig(d_model=a["d_model"], n_layer=a["n_layer"],
            vocab_size=rows, num_labels=a.get("num_classes", 2), rcps=True,
            bidirectional=True, bidirectional_strategy="add", bidirectional_weight_tie=True,
            complement_map=dict(enumerate(CharacterTokenizer.complement_map)),
            pad_vocab_size_multiple=1)
        model = CaduceusForSequenceClassification(cfg, pooling_strategy=a.get("pooling", "mean"))
        return model, mod.CaduceusDataset(test_csv, tok, a.get("seq_len", 512)), rows
    model = mod.CaduceusClassifier(
        CaduceusConfig=CaduceusConfig, Caduceus=Caduceus,
        vocab_size=getattr(tok, "vocab_size", 7),
        d_model=a.get("d_model", 256), n_layer=a.get("n_layer", 4),
        num_classes=a.get("num_classes", 2),
        rcps=not a.get("no_rcps", False),
        bidirectional=not a.get("no_bidirectional", False),
        dropout=a.get("dropout", 0.1))
    return model, mod.CaduceusDataset(test_csv, tok, a.get("seq_len", 512)), \
        getattr(tok, "vocab_size", None)


def build_hybrid(args, root, ckpt, test_csv, _):
    path = args.script_hybrid or os.path.join(root, "hybrid/train_hybrid.py")
    mod = load_module(path, "rs_train_hybrid")
    a = ckpt_args(ckpt)
    # Readout settings can change predictions without changing state-dict shapes.
    options = {k: a[k] for k in ("pooling", "rc_average", "no_attention") if k in a}
    model = mod.HybridClassifier(
        vocab_size=mod.VOCAB_SIZE,
        d_model=a.get("d_model", 256), n_mamba=a.get("n_mamba", 8),
        attn_pos=a.get("attn_pos", 4), attn_heads=a.get("attn_heads", 8),
        num_classes=a.get("num_classes", 2),
        attn_dropout=a.get("attn_dropout", 0.1), **options)
    return model, mod.HybridDataset(test_csv, a.get("seq_len", 512)), mod.VOCAB_SIZE


BUILDERS = {
    "basset_small": build_basset, "basset_full": build_basset,
    "mamba": build_mamba, "hyena": build_hyena,
    "caduceus": build_caduceus, "hybrid": build_hybrid,
}


# ─────────────────────────────────────────────────────────────────────────────
#  stage 1 — score
# ─────────────────────────────────────────────────────────────────────────────
def probs_name(name, split):
    """Keeps the historical name for the test split."""
    return f"{name}_test_probs.npy" if split == "test" else f"{name}_{split}_probs.npy"


def score_model(name, args, root, ckpt_root, probs_dir, labels, split_csv):
    out_npy = os.path.join(probs_dir, probs_name(name, args.split))
    folder = os.path.join(ckpt_root, MODELS[name][1])
    ckpt_path = find_ckpt(folder, args.__dict__[f"ckpt_{name}"])
    if ckpt_path is None or not os.path.exists(ckpt_path):
        print(f"  [{name}] SKIP: no checkpoint in {folder}")
        return None

    print(f"\n  [{name}] {os.path.basename(ckpt_path)}")
    try:
        import torch
        from torch.utils.data import DataLoader

        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        step_note = check_step(ckpt_path, ckpt, args.allow_step_mismatch)
        if step_note:
            print(f"         WARNING: {step_note}")
        print(f"         trained to step {ckpt.get('step')}")
        script_path = args.__dict__.get(f"script_{name}") or os.path.join(root, MODELS[name][0])
        model, dataset, vocab = BUILDERS[name](args, root, ckpt, split_csv, name)
        if not np.array_equal(dataset.labels, labels):
            raise ValueError("dataset labels disagree with the annotation table")
        check_vocab(name, ckpt["model"], vocab)
        model.load_state_dict(ckpt["model"])          # strict: catches any mismatch
        n_par = sum(p.numel() for p in model.parameters())
        print(f"         rebuilt, {n_par/1e6:.2f}M parameters")
        model.to(device).eval()

        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
        probs = []
        with torch.no_grad():
            for batch in loader:
                x = batch[0].to(device)
                logits = model(x)
                if hasattr(logits, "logits"):
                    logits = logits.logits
                probs.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
        probs = np.concatenate(probs)
        check_probs(probs, labels)
        stored = ckpt.get("args", ckpt.get("config", {}))
        entry = {
            "model": name,
            "split": args.split,
            "checkpoint": os.path.basename(ckpt_path),
            "checkpoint_sha256": sha256(ckpt_path),
            "step": ckpt.get("step"),
            "step_note": step_note,
            "stored_args": {k: v for k, v in
                            (vars(stored) if hasattr(stored, "__dict__")
                             else dict(stored or {})).items()
                            if isinstance(v, (int, float, str, bool, type(None)))},
            "training_script": os.path.relpath(script_path, root).replace("\\", "/"),
            "training_script_sha256": sha256(script_path) if os.path.exists(script_path) else None,
            "tokenizer_vocab_size": vocab,
            "checkpoint_embedding_rows": embedding_rows(ckpt["model"]),
            "n_parameters": int(n_par),
            "device": str(device),
            "torch_version": torch.__version__,
            "split_csv": os.path.relpath(split_csv, root).replace("\\", "/"),
            "split_sha256": sha256(split_csv),
            "n_rows": int(len(probs)),
            "n_positives": int(labels.sum()),
            "probs_sha256": digest_array(probs),
            "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    except Exception as exc:                           # noqa: BLE001 - report and continue
        print(f"         FAILED: {type(exc).__name__}: {exc}")
        return None

    if os.path.exists(out_npy) and not args.overwrite:
        print(f"         using fresh scores in memory, preserving {out_npy} "
              f"(use --overwrite to replace)")
        return probs
    os.makedirs(probs_dir, exist_ok=True)
    np.save(out_npy, probs)
    write_manifest(out_npy, entry)
    print(f"         saved {out_npy}")
    print(f"         saved {manifest_path(out_npy)}")
    return probs


# ─────────────────────────────────────────────────────────────────────────────
#  stage 2 — analyse
# ─────────────────────────────────────────────────────────────────────────────
def read_flags(path):
    cols = {k: [] for k in ("chrom", "label", "in_cds", "in_exon", "in_pc_exon", "in_gene")}
    with open(path, newline="") as f:
        for i, r in enumerate(csv.DictReader(f)):
            if int(r.get("idx", i)) != i:
                raise ValueError(f"unexpected flags index at row {i}")
            cols["chrom"].append(r["chrom"])
            for k in ("label", "in_cds", "in_exon", "in_pc_exon", "in_gene"):
                if r[k] not in ("0", "1"):
                    raise ValueError(f"invalid {k} at flags row {i}")
                cols[k].append(int(r[k]))
    if not cols["label"]:
        raise ValueError("empty region flags")
    out = {k: np.asarray(v) for k, v in cols.items() if k != "chrom"}
    out["chrom"] = np.asarray(cols["chrom"])
    return out


def check_split(path, flags):
    # The original split contains no position or unique ID. This catches changes
    # in label/chromosome order but cannot detect a swap within the same group.
    n = len(flags["label"])
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != n:
        raise ValueError(f"test split has {len(rows)} rows, flags have {n}")
    for i, row in enumerate(rows):
        if (int(row["label"]) != flags["label"][i]
                or row.get("chrom", row.get("chromosome")) != flags["chrom"][i]):
            raise ValueError(f"test split and flags disagree at row {i}")


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def analyse(flags, probs, out_path):
    y = flags["label"]
    cds, exon, gene = flags["in_cds"], flags["in_exon"], flags["in_gene"]
    results = {"n_test": int(len(y)),
               "region_composition": {}, "annotation_only": {}, "models": {}}

    for key, arr in (("exon", exon), ("cds", cds),
                     ("pc_exon", flags["in_pc_exon"]), ("gene", gene)):
        results["region_composition"][key] = {
            "positives_pct": round(100 * float(arr[y == 1].mean()), 2),
            "negatives_pct": round(100 * float(arr[y == 0].mean()), 2),
            "auroc_flag_alone": round(auc(y, arr.astype(float)), 4)}
    combined = 4 * cds + 2 * exon + gene
    results["annotation_only"]["combined_score_auroc"] = round(auc(y, combined), 4)

    print("\n" + "=" * 78)
    print("  REGION COMPOSITION OF THE TEST SET (centre base)")
    print("=" * 78)
    print(f"  {'region':<26}{'positives':>12}{'negatives':>12}{'AUROC alone':>14}")
    for key, r in results["region_composition"].items():
        print(f"  {key:<26}{r['positives_pct']:>11.2f}%{r['negatives_pct']:>11.2f}%"
              f"{r['auroc_flag_alone']:>14.4f}")
    print(f"  {'combined 4*CDS + 2*exon + gene':<26}{'':>12}{'':>12}"
          f"{results['annotation_only']['combined_score_auroc']:>14.4f}")

    in_cds = cds == 1
    in_exon = exon == 1
    out_cds = cds == 0
    print(f"\n  stratum sizes: inside CDS {int(y[in_cds].sum())} pos / "
          f"{int((1 - y[in_cds]).sum())} neg   |   outside CDS "
          f"{int(y[out_cds].sum())} pos / {int((1 - y[out_cds]).sum())} neg")

    if not probs:
        print("\n  No valid model probabilities available for this analysis.")
    else:
        print("\n" + "=" * 78)
        print("  MODEL AUROC, FULL TEST vs WITHIN REGION STRATA")
        print("=" * 78)
        print(f"  {'model':<16}{'full test':>11}{'in CDS':>10}{'in exon':>10}"
              f"{'outside CDS':>13}{'drop':>8}")
        for name, p in probs.items():
            row = {
                "auroc_full": round(auc(y, p), 4),
                "auroc_within_cds": round(auc(y[in_cds], p[in_cds]), 4),
                "auroc_within_exon": round(auc(y[in_exon], p[in_exon]), 4),
                "auroc_outside_cds": round(auc(y[out_cds], p[out_cds]), 4),
                "score_predicts_cds_all": round(auc(cds, p), 4),
                "score_predicts_cds_negatives_only": round(auc(cds[y == 0], p[y == 0]), 4),
                "per_chromosome": {},
            }
            for ch in sorted(set(flags["chrom"].tolist())):
                k = flags["chrom"] == ch
                kc = k & in_cds
                row["per_chromosome"][ch] = {
                    "auroc_full": round(auc(y[k], p[k]), 4),
                    "auroc_within_cds": round(auc(y[kc], p[kc]), 4)}
            row["drop_full_minus_within_cds"] = round(
                row["auroc_full"] - row["auroc_within_cds"], 4)
            results["models"][name] = row
            print(f"  {name:<16}{row['auroc_full']:>11.4f}{row['auroc_within_cds']:>10.4f}"
                  f"{row['auroc_within_exon']:>10.4f}{row['auroc_outside_cds']:>13.4f}"
                  f"{row['drop_full_minus_within_cds']:>8.4f}")

        print("\n  Does the model's score track coding status rather than cancer?")
        print(f"  {'model':<16}{'AUROC score->CDS (all)':>24}{'(negatives only)':>20}")
        for name, row in results["models"].items():
            print(f"  {name:<16}{row['score_predicts_cds_all']:>24.4f}"
                  f"{row['score_predicts_cds_negatives_only']:>20.4f}")

        print("\n  A drop within CDS is consistent with a coding-region shortcut.")
        print("  This subset also changes the mix of sites, so the drop alone cannot establish causality.")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  saved {out_path}")
    return results


# ─────────────────────────────────────────────────────────────────────────────
def default_flags(root, split, given):
    """test keeps the committed flags file; other splits use the annotation table."""
    if given != FLAGS_CSV:
        return given
    if split == "test":
        return FLAGS_CSV
    return os.path.join(root, "diagnostics", "annotation", f"{split}_annotation.csv")


def check_expectations(spec, probs, y):
    """--expect hyena=0.9683,mamba=0.9479 - catches a wrong tokenizer or row order."""
    problems = []
    print("\n  checking scores against the published values")
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        name, _, want = item.partition("=")
        name = name.strip()
        try:
            want = float(want)
        except ValueError:
            problems.append(f"{item}: not a number")
            continue
        if name not in probs:
            print(f"    {name:<16} not scored in this run")
            continue
        got = auc(y, probs[name])
        delta = got - want
        ok = abs(delta) <= 0.002
        print(f"    {name:<16} published {want:.4f}   this run {got:.4f}   "
              f"difference {delta:+.4f}   {'OK' if ok else 'MISMATCH'}")
        if not ok:
            problems.append(f"{name}: {got:.4f} vs {want:.4f}")
    if problems:
        print("\n  A mismatch means the rebuilt model is not the one that produced the\n"
              "  published number. The usual causes are a different tokenizer, a\n"
              "  different readout setting, or a different row order. Do not use these\n"
              "  arrays for subgroup analysis until it is resolved:")
        for item in problems:
            print(f"    - {item}")
    return problems


def main():
    args = parse_args()
    root = os.path.abspath(args.root)
    ckpt_root = os.path.abspath(args.ckpt_dir or root)
    probs_dir = args.probs_dir or os.path.join(root, "reports")
    suffix = "" if args.split == "test" else f"_{args.split}"
    out_path = args.out or os.path.join(root, "reports",
                                        f"region_shortcut_results{suffix}.json")
    flags_path = default_flags(root, args.split, args.flags)

    if not os.path.exists(flags_path):
        hint = (f"  python {os.path.join(HERE, 'make_region_flags.py')} --root {root}"
                if args.split == "test" else
                f"  python {os.path.join(root, 'diagnostics', 'annotation', 'annotate_windows.py')}"
                f" --split {args.split}")
        raise SystemExit(f"missing {flags_path}\nGenerate it first:\n{hint}")
    flags = read_flags(flags_path)
    split_csv = os.path.join(root, "dataset", "splits", f"{args.split}.csv")
    if args.score or os.path.exists(split_csv):
        check_split(split_csv, flags)
    labels = flags["label"]
    print(f"split: {args.split}   rows: {len(labels):,}  "
          f"({int(labels.sum()):,} cancer / {int((1 - labels).sum()):,} normal)")
    print(f"annotation table: {os.path.relpath(flags_path, root)}")

    names = list(MODELS) if args.models == "all" else [m.strip() for m in args.models.split(",")]
    bad = [m for m in names if m not in MODELS]
    if bad:
        raise SystemExit(f"unknown model(s): {bad}. Known: {list(MODELS)}")

    probs = {}
    if args.score:
        print("\nSCORING MODELS")
        for name in names:
            arr = score_model(name, args, root, ckpt_root, probs_dir, labels, split_csv)
            if arr is not None:
                probs[name] = arr
    else:
        print("\nREADING SAVED ARRAYS (--no-score)")
        for name in names:
            path = os.path.join(probs_dir, probs_name(name, args.split))
            if not os.path.exists(path):
                continue
            try:
                arr = np.load(path, allow_pickle=False)
                check_probs(arr, labels)
            except (OSError, EOFError, ValueError) as exc:
                print(f"  {name:<16} ignoring {path}: {exc}")
                continue
            ok, message = verify_manifest(path, arr, split_csv)
            print(f"  {name:<16} {'verified' if ok else 'UNVERIFIED'}: {message}")
            if not ok:
                print("                   row order and checkpoint are not established "
                      "for this array; treat its subgroup numbers as provisional")
            probs[name] = arr

    results = analyse(flags, probs, out_path)
    if args.expect and probs:
        problems = check_expectations(args.expect, probs, labels)
        results["expectation_problems"] = problems
        with open(out_path, "w") as fh:
            json.dump(results, fh, indent=2)
    if args.score and not probs:
        raise SystemExit("No model was scored successfully. Check the errors above.")


if __name__ == "__main__":
    main()

"""
train_hybrid.py — Hybrid Mamba+Attention baseline for cancer DNA classification.

Default architecture:
    8 Mamba layers + 1 MultiheadAttention layer inserted at position 5 (middle).
    All layers use Pre-LayerNorm + residual pattern.

    Layer 1: Mamba
    Layer 2: Mamba
    Layer 3: Mamba
    Layer 4: Mamba
    Layer 5: MultiheadAttention (8 heads)
    Layer 6: Mamba
    Layer 7: Mamba
    Layer 8: Mamba
    Layer 9: Mamba

Task:
    Inputs:  512bp DNA windows (character-level tokenization, vocab=7)
    Outputs: recorded somatic site (1) / sampled reference control (0)
    Splits:  chromosome-disjoint train/val/test from dataset/splits/

Use --no_attention for a control with this trainer's normalization and update
schedule. Use --pooling gated for a learned center/context blend and
--rc_average for a separate two-orientation experiment.

Run:
    python train_hybrid.py --save_dir ./checkpoints_hybrid
    python train_hybrid.py --resume ./checkpoints_hybrid/step_5000.pt
    python train_hybrid.py --pooling gated --validation_only --save_dir ./checkpoints_gate42
"""

import os
import time
import argparse
import csv
import json
import hashlib
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ─────────────────────────────────────────────────────────────────────────────
#  TOKENIZER  (Hybrid vocabulary)
# ─────────────────────────────────────────────────────────────────────────────
DNA_VOCAB  = {"A": 0, "C": 1, "G": 2, "T": 3, "N": 4, "[PAD]": 5, "[UNK]": 6}
VOCAB_SIZE = 7
POOLING = ("mean", "center", "fixed", "gated")


def encode(seq: str, seq_len: int = 512) -> torch.Tensor:
    seq  = seq.upper()[:seq_len]
    ids  = [DNA_VOCAB.get(c, DNA_VOCAB["[UNK]"]) for c in seq]
    if len(ids) < seq_len:
        ids += [DNA_VOCAB["[PAD]"]] * (seq_len - len(ids))
    return torch.tensor(ids, dtype=torch.long)


# ─────────────────────────────────────────────────────────────────────────────
#  DATASET
# ─────────────────────────────────────────────────────────────────────────────
class HybridDataset(Dataset):
    def __init__(self, csv_path: str, seq_len: int = 512):
        self.seq_len   = seq_len
        self.sequences = []
        self.labels    = []
        self.chroms    = []

        with open(csv_path, newline="") as f:
            reader    = csv.DictReader(f)
            chrom_col = "chromosome" if "chromosome" in reader.fieldnames else "chrom"
            for row in reader:
                self.sequences.append(row["sequence"].strip().upper())
                self.labels.append(int(row["label"]))
                self.chroms.append(row.get(chrom_col, ""))

        cancer = sum(self.labels)
        print(f"  {os.path.basename(csv_path):14s}  n={len(self.sequences):>7,}  "
              f"cancer={cancer:>7,}  normal={len(self.labels)-cancer:>7,}")

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return (encode(self.sequences[idx], self.seq_len),
                torch.tensor(self.labels[idx], dtype=torch.long))


# ─────────────────────────────────────────────────────────────────────────────
#  MODEL COMPONENTS
# ─────────────────────────────────────────────────────────────────────────────
class MambaLayer(nn.Module):
    """Pre-LN + official mamba-ssm CUDA Mamba + residual."""
    def __init__(self, d_model: int, d_state: int = 16,
                 d_conv: int = 4, expand: int = 2):
        super().__init__()
        from mamba_ssm import Mamba

        self.norm  = nn.LayerNorm(d_model)
        self.mamba = Mamba(d_model=d_model, d_state=d_state,
                           d_conv=d_conv, expand=expand)

    def forward(self, x):
        return x + self.mamba(self.norm(x))


class AttentionLayer(nn.Module):
    """Pre-LN + full multi-head self-attention + residual.

    Full attention at L=512 is cheap and removes context-length confounds
    from the Hybrid vs Mamba comparison.
    """
    def __init__(self, d_model: int, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads,
            dropout=dropout, batch_first=True,
        )

    def forward(self, x):
        normed   = self.norm(x)
        out, _   = self.attn(normed, normed, normed, need_weights=False)
        return x + out


class CenterPooling(nn.Module):
    """Combine the representation at the labelled position with the window mean."""

    def __init__(self, d_model, mode):
        super().__init__()
        if mode not in POOLING:
            raise ValueError(f"Unknown pooling mode: {mode}")
        self.mode = mode
        if mode == "gated":
            # Zero logits start the gate at the fixed 50:50 control.
            self.center_weight = nn.Parameter(torch.zeros(d_model))
            self.mean_weight = nn.Parameter(torch.zeros(d_model))
            self.bias = nn.Parameter(torch.zeros(d_model))

    def forward(self, h, anchor):
        if self.mode == "mean":
            return h.mean(dim=1)
        center = h[:, anchor]
        if self.mode == "center":
            return center
        context = h.mean(dim=1)
        if self.mode == "fixed":
            return (center + context) * 0.5
        gate = torch.sigmoid(self.center_weight * center + self.mean_weight * context + self.bias)
        return gate * center + (1 - gate) * context


class HybridClassifier(nn.Module):
    """Defaults retain the original Hybrid computation and state-dict keys."""
    def __init__(
        self,
        vocab_size:   int   = VOCAB_SIZE,
        d_model:      int   = 256,
        n_mamba:      int   = 8,
        attn_pos:     int   = 4,      # 0-indexed → layer 5 of 9
        attn_heads:   int   = 8,
        num_classes:  int   = 2,
        attn_dropout: float = 0.1,
        pooling:      str   = "mean",
        rc_average:   bool  = False,
        no_attention: bool  = False,
    ):
        super().__init__()
        if n_mamba < 0 or (not no_attention and not 0 <= attn_pos <= n_mamba):
            raise ValueError("Invalid Mamba depth or attention position")
        if rc_average and vocab_size != VOCAB_SIZE:
            raise ValueError("Reverse complementation requires the Hybrid vocabulary")
        self.rc_average = rc_average
        # A<->T, C<->G. N, PAD and UNK retain their IDs.
        self.register_buffer("complement", torch.tensor([3, 2, 1, 0, 4, 5, 6]),
                             persistent=False)
        self.embed = nn.Embedding(vocab_size, d_model)

        layers = []
        for i in range(n_mamba + int(not no_attention)):
            if not no_attention and i == attn_pos:
                layers.append(AttentionLayer(d_model, n_heads=attn_heads,
                                             dropout=attn_dropout))
            else:
                layers.append(MambaLayer(d_model))
        self.layers     = nn.ModuleList(layers)
        self.final_norm = nn.LayerNorm(d_model)
        self.pool       = CenterPooling(d_model, pooling)
        self.head       = nn.Linear(d_model, num_classes)

    def _one_orientation(self, ids, anchor):
        h = self.embed(ids)          # (B, L, D)
        for layer in self.layers:
            h = layer(h)
        return self.head(self.pool(self.final_norm(h), anchor))

    def forward(self, ids, anchor=None):
        # Forward windows have 255 bases before the labelled site and 256 after.
        length = ids.size(1)
        if anchor is None:
            anchor = (length - 1) // 2
        if not 0 <= anchor < length:
            raise ValueError("Anchor outside sequence")
        logits = self._one_orientation(ids, anchor)
        if not self.rc_average:
            return logits
        rc_ids = self.complement[ids.flip(1)]
        # The same site moves from 255 to 256 in a reversed 512-base window.
        reverse = self._one_orientation(rc_ids, length - 1 - anchor)
        return (logits + reverse) * 0.5


# ─────────────────────────────────────────────────────────────────────────────
#  METRICS
# ─────────────────────────────────────────────────────────────────────────────
def compute_metrics(preds: torch.Tensor, labels: torch.Tensor) -> dict:
    tp = ((preds == 1) & (labels == 1)).sum().item()
    fp = ((preds == 1) & (labels == 0)).sum().item()
    fn = ((preds == 0) & (labels == 1)).sum().item()
    tn = ((preds == 0) & (labels == 0)).sum().item()
    acc  = (tp + tn) / (tp + fp + fn + tn + 1e-8)
    prec = tp / (tp + fp + 1e-8)
    rec  = tp / (tp + fn + 1e-8)
    f1   = 2 * prec * rec / (prec + rec + 1e-8)
    return {"acc": acc, "precision": prec, "recall": rec, "f1": f1}


def compute_auc(logits: torch.Tensor, labels: torch.Tensor) -> float:
    from sklearn.metrics import roc_auc_score

    labels_np = labels.cpu().numpy()
    if len(set(labels_np.tolist())) < 2:
        return float("nan")
    probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
    return float(roc_auc_score(labels_np, probs))


# ─────────────────────────────────────────────────────────────────────────────
#  OPTIMIZER / CHECKPOINT
# ─────────────────────────────────────────────────────────────────────────────
def build_optimizer(model, args):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "bias" in name or "norm" in name.lower():
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [{"params": decay,    "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95),
    )


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_checkpoint(path, step, model, optimizer, scheduler, args, scaler, best_auc, batches):
    torch.save({
        "step": step, "args": vars(args),
        "best_val_auc": best_auc, "batches": batches,
        "scaler": scaler.state_dict(), "rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
    }, path)
    print(f"  [saved] {path}")


def check_config(old, args):
    legacy = {"pooling": "mean", "rc_average": False, "no_attention": False}
    for key in ("pooling", "rc_average", "no_attention", "seed", "split_hashes",
                "lr", "batch_size", "grad_accum", "weight_decay", "warmup_steps",
                "max_steps", "attn_heads", "attn_dropout", "seq_len", "clip_grad",
                "n_mamba", "attn_pos", "d_model", "num_classes", "save_every"):
        saved = old.get(key, legacy.get(key))
        if saved is not None and saved != getattr(args, key):
            raise ValueError(f"Resume mismatch for {key}. Use the same run configuration.")


def load_checkpoint(path, model, optimizer, scheduler, args, scaler):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    check_config(ckpt["args"], args)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    if "scaler" in ckpt:
        scaler.load_state_dict(ckpt["scaler"])
        torch.set_rng_state(ckpt["rng"])
        if ckpt["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(ckpt["cuda_rng"])
    else:
        print("Legacy checkpoint lacks RNG, seed and split provenance. Resume is approximate.")
    return (ckpt["step"], ckpt.get("best_val_auc"),
            ckpt.get("batches", ckpt["step"] * args.grad_accum))


# ─────────────────────────────────────────────────────────────────────────────
#  EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
def evaluate(model, loader, device, loss_fn=None):
    model.eval()
    logits_all, labels_all = [], []
    loss_sum, count = 0.0, 0
    with torch.no_grad():
        for ids, y in loader:
            ids   = ids.to(device)
            y_dev = y.to(device)
            logits = model(ids)
            if loss_fn is not None:
                loss_sum += loss_fn(logits, y_dev).item() * len(y)
                count += len(y)
            logits_all.append(logits.cpu())
            labels_all.append(y)
    avg_loss = loss_sum / max(1, count) if loss_fn else None
    return torch.cat(logits_all), torch.cat(labels_all), avg_loss


def write_results(args, results):
    path = args.results_json or os.path.join(args.save_dir, "results.json")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2, allow_nan=False)
    print(f"  Results saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description="Hybrid Mamba+Attention baseline for cancer DNA classification")

    # Data
    p.add_argument("--splits_dir",   type=str,
                   default="/content/drive/MyDrive/Mamba-DNA-1/dataset/splits")
    p.add_argument("--seq_len",      type=int,   default=512)
    p.add_argument("--num_classes",  type=int,   default=2)

    # Model
    p.add_argument("--d_model",      type=int,   default=256)
    p.add_argument("--n_mamba",      type=int,   default=8,
                   help="Number of Mamba layers")
    p.add_argument("--attn_pos",     type=int,   default=4,
                   help="0-indexed position of the attention layer in the stack")
    p.add_argument("--attn_heads",   type=int,   default=8)
    p.add_argument("--attn_dropout", type=float, default=0.1)
    p.add_argument("--pooling", choices=POOLING, default="mean")
    p.add_argument("--rc_average", action="store_true",
                   help="Average the logits from both orientations, including during training")
    p.add_argument("--no_attention", action="store_true", help="Same trainer without attention")

    # Training
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--validation_only", action="store_true",
                   help="Develop on train and validation only. Never read test.csv.")
    p.add_argument("--batch_size",   type=int,   default=16)
    p.add_argument("--grad_accum",   type=int,   default=2)
    p.add_argument("--lr",           type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_steps", type=int,   default=500)
    p.add_argument("--max_steps",    type=int,   default=50000)
    p.add_argument("--clip_grad",    type=float, default=1.0)

    # Logging / saving
    p.add_argument("--log_every",    type=int,   default=100)
    p.add_argument("--save_every",   type=int,   default=1000)
    p.add_argument("--save_dir",     type=str,   default=None)
    p.add_argument("--resume",       type=str,   default=None,
                   help="Path to checkpoint to resume from")
    p.add_argument("--results_json", type=str,   default=None)

    args = p.parse_args()
    if min(args.batch_size, args.grad_accum, args.max_steps, args.log_every,
           args.save_every, args.seq_len) < 1 or not 0 <= args.seed < 2**32:
        p.error("Use positive batch size, sequence length and step counts, and a uint32 seed")
    if args.save_dir is None:
        args.save_dir = "./checkpoints_hybrid"
        if args.pooling != "mean" or args.rc_average or args.no_attention or args.validation_only:
            args.save_dir += (f"_{args.pooling}" + ("_rc" if args.rc_average else "") +
                              ("_noattn" if args.no_attention else "") + f"_{args.seed}")
    return args


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    from sklearn.metrics import average_precision_score, roc_auc_score
    from transformers import get_cosine_schedule_with_warmup

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    best_path = os.path.join(args.save_dir, "best_val.pt")
    if not args.resume and os.path.exists(best_path):
        raise FileExistsError(f"Existing run in {args.save_dir}. Resume it or choose a new --save_dir.")

    print("=" * 60)
    print(f"  Hybrid | pooling={args.pooling} | rc_average={args.rc_average} | seed={args.seed}")
    print(f"  Device   : {device}")
    if device.type == "cuda":
        print(f"  GPU      : {torch.cuda.get_device_name(0)}")
    print(f"  d_model  : {args.d_model}")
    print(f"  Stack    : {args.n_mamba} Mamba, attention={not args.no_attention}")
    if not args.no_attention:
        print(f"  attn pos : layer {args.attn_pos + 1} of {args.n_mamba + 1}")
        print(f"  attn     : {args.attn_heads} heads, dropout={args.attn_dropout}")
    print(f"  seq_len  : {args.seq_len}   classes : {args.num_classes}")
    print("=" * 60)
    print(f"DNA vocabulary size: {VOCAB_SIZE}")

    # ── Datasets ──────────────────────────────────────────────────────────────
    print(f"\nLoading splits from: {args.splits_dir}")
    train_csv = os.path.join(args.splits_dir, "train.csv")
    val_csv   = os.path.join(args.splits_dir, "val.csv")
    test_csv  = os.path.join(args.splits_dir, "test.csv")
    files = [train_csv, val_csv] if args.validation_only else [train_csv, val_csv, test_csv]
    args.split_hashes = {os.path.basename(f): file_hash(f) for f in files}
    args.script_sha256 = file_hash(__file__)

    train_ds = HybridDataset(train_csv, args.seq_len)
    val_ds   = HybridDataset(val_csv,   args.seq_len)
    if args.pooling != "mean" or args.rc_average:
        for ds in (train_ds, val_ds):
            if any(len(s) != args.seq_len for s in ds.sequences):
                raise ValueError("Anchor pooling and RC require full-length, unpadded windows")
    order = torch.Generator()
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              drop_last=True,  num_workers=2 if use_cuda else 0,
                              pin_memory=use_cuda, generator=order)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=2 if use_cuda else 0, pin_memory=use_cuda,
                              generator=torch.Generator().manual_seed(args.seed))
    if not len(train_loader):
        raise ValueError("Training split is smaller than one batch")
    print(f"  minibatches/epoch : {len(train_loader)}")

    # ── Model ─────────────────────────────────────────────────────────────────
    print(f"\nBuilding HybridClassifier ...")
    model = HybridClassifier(
        vocab_size   = VOCAB_SIZE,
        d_model      = args.d_model,
        n_mamba      = args.n_mamba,
        attn_pos     = args.attn_pos,
        attn_heads   = args.attn_heads,
        num_classes  = args.num_classes,
        attn_dropout = args.attn_dropout,
        pooling      = args.pooling,
        rc_average   = args.rc_average,
        no_attention = args.no_attention,
    ).to(device)

    n_params      = sum(p.numel() for p in model.parameters())
    n_mamba_param = sum(p.numel() for layer in model.layers
                        if isinstance(layer, MambaLayer)
                        for p in layer.parameters())
    n_attn_param  = sum(p.numel() for layer in model.layers
                        if isinstance(layer, AttentionLayer)
                        for p in layer.parameters())
    print(f"  Parameters : {n_params/1e6:.2f}M")
    print(f"    Mamba ({args.n_mamba} layers) : {n_mamba_param/1e6:.2f}M")
    print(f"    Attention : {n_attn_param/1e6:.2f}M")
    print(f"    Pooling parameters : {sum(p.numel() for p in model.pool.parameters())}")

    # ── Optimizer + scheduler ─────────────────────────────────────────────────
    optimizer = build_optimizer(model, args)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps   = args.warmup_steps,
        num_training_steps = args.max_steps,
    )
    scaler  = torch.amp.GradScaler("cuda", enabled=use_cuda)
    loss_fn = nn.CrossEntropyLoss()

    os.makedirs(args.save_dir, exist_ok=True)

    # ── Resume ────────────────────────────────────────────────────────────────
    global_step, batches, best_val_auc = 0, 0, -1.0
    if args.resume:
        global_step, best_val_auc, batches = load_checkpoint(
            args.resume, model, optimizer, scheduler, args, scaler)
        if os.path.exists(best_path):
            best = torch.load(best_path, map_location="cpu", weights_only=True)
            check_config(best["args"], args)
            if best.get("best_val_auc") is None:
                # Legacy runs did not save their best validation metric.
                model.load_state_dict(best["model"])
                best_val_auc = compute_auc(*evaluate(model, val_loader, device)[:2])
                model.load_state_dict(torch.load(args.resume, map_location="cpu",
                                                 weights_only=True)["model"])
            else:
                if best["step"] > global_step or best["best_val_auc"] != best_val_auc:
                    raise ValueError("best_val.pt and the resume step disagree. Check the run directory.")
                best_val_auc = best["best_val_auc"]
            del best
        elif best_val_auc is not None and best_val_auc >= 0:
            raise FileNotFoundError("Resume requires the run's best_val.pt in --save_dir")
        else:
            best_val_auc = -1.0
        print(f"  Resumed from step {global_step}")

    # ── Training loop ─────────────────────────────────────────────────────────
    print("\nStarting training...")
    model.train()
    optimizer.zero_grad()

    running_loss = 0.0
    all_preds, all_labels_buf = [], []
    t0           = time.time()
    accum_count  = 0

    epoch, consumed = divmod(batches, len(train_loader))
    while global_step < args.max_steps:
        order.manual_seed(args.seed + epoch)
        for i, (ids, y) in enumerate(train_loader):
            if i < consumed:
                continue
            if global_step >= args.max_steps:
                break
            batches += 1

            ids = ids.to(device)
            y   = y.to(device)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                logits = model(ids)
                loss   = loss_fn(logits, y) / args.grad_accum

            scaler.scale(loss).backward()
            accum_count += 1
            running_loss += loss.item() * args.grad_accum
            all_preds.append(logits.detach().argmax(dim=-1).cpu())
            all_labels_buf.append(y.cpu())

            if accum_count >= args.grad_accum:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                accum_count  = 0
                if scaler.get_scale() < old_scale:
                    continue  # Overflow skipped the optimizer update.
                scheduler.step()
                global_step += 1

                if global_step % args.log_every == 0:
                    avg_loss = running_loss / len(all_preds)
                    m        = compute_metrics(torch.cat(all_preds),
                                               torch.cat(all_labels_buf))
                    lr_now   = scheduler.get_last_lr()[0]
                    print(f"step {global_step:>5} | loss {avg_loss:.4f} | "
                          f"acc {m['acc']:.3f} | f1 {m['f1']:.3f} | "
                          f"prec {m['precision']:.3f} | rec {m['recall']:.3f} | "
                          f"lr {lr_now:.1e} | {time.time()-t0:.0f}s")
                    running_loss = 0.0
                    all_preds, all_labels_buf = [], []
                    t0 = time.time()

                if global_step % args.save_every == 0 or global_step == args.max_steps:
                    v_logits, v_labels, v_loss = evaluate(
                        model, val_loader, device, loss_fn)
                    v_auc = compute_auc(v_logits, v_labels)
                    vm    = compute_metrics(v_logits.argmax(-1), v_labels)
                    print(f"\n  [VAL] loss {v_loss:.4f} | auc {v_auc:.4f} | "
                          f"acc {vm['acc']:.3f} | f1 {vm['f1']:.3f} | "
                          f"prec {vm['precision']:.3f} | rec {vm['recall']:.3f}")

                    if not np.isfinite(v_auc):
                        raise ValueError("Validation requires both classes and finite scores")
                    if v_auc > best_val_auc:
                        best_val_auc = v_auc
                        save_checkpoint(best_path, global_step, model, optimizer, scheduler,
                                        args, scaler, best_val_auc, batches)
                        print(f"  [BEST VAL AUC] {v_auc:.4f} at step {global_step}\n")
                    save_checkpoint(f"{args.save_dir}/step_{global_step}.pt", global_step,
                                    model, optimizer, scheduler, args, scaler, best_val_auc, batches)
                    model.train()

        epoch += 1
        consumed = 0

    save_checkpoint(f"{args.save_dir}/final.pt",
                    global_step, model, optimizer, scheduler, args, scaler, best_val_auc, batches)
    print("\nTraining complete.")

    ckpt = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model"])
    best_step = ckpt["step"]
    del ckpt
    print(f"  Loaded best_val.pt from step {best_step} (best_val_auc={best_val_auc:.4f})")
    results = {
        "model": "Hybrid without attention" if args.no_attention else "Hybrid Mamba+Attn",
        "num_parameters": n_params,
        "training_setup": vars(args).copy(),
        "best_val_step": best_step,
        "best_val_auc": best_val_auc,
        "best_checkpoint_sha256": file_hash(best_path),
    }
    if args.validation_only:
        logits, labels, _ = evaluate(model, val_loader, device)
        probs = torch.softmax(logits.float(), dim=-1)[:, 1].numpy()
        results["val_average_precision"] = float(average_precision_score(labels.numpy(), probs))
        np.save(os.path.join(args.save_dir, "val_probs.npy"), probs)
        write_results(args, results)
        return

    # ── Final test evaluation ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  FINAL TEST EVALUATION")
    print("=" * 60)

    test_ds = HybridDataset(test_csv, args.seq_len)
    if (args.pooling != "mean" or args.rc_average) and any(
            len(s) != args.seq_len for s in test_ds.sequences):
        raise ValueError("Anchor pooling and RC require full-length, unpadded windows")
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=2 if use_cuda else 0, pin_memory=use_cuda)
    t_logits, t_labels, _ = evaluate(model, test_loader, device)
    test_auc   = compute_auc(t_logits, t_labels)
    test_preds = t_logits.argmax(-1)
    tm = compute_metrics(test_preds, t_labels)

    print(f"\n  Overall test AUC : {test_auc:.4f}")
    print(f"  Acc  : {tm['acc']:.4f}   F1   : {tm['f1']:.4f}")
    print(f"  Prec : {tm['precision']:.4f}   Rec  : {tm['recall']:.4f}")

    # Per-chromosome AUC
    print("\n  Per-chromosome test AUC:")
    test_chroms_arr = np.array(test_ds.chroms)
    test_probs_np   = torch.softmax(t_logits, dim=-1)[:, 1].numpy()
    test_labels_np  = t_labels.numpy()

    per_chrom = {}
    for chrom in sorted(set(test_ds.chroms)):
        mask = test_chroms_arr == chrom
        if mask.sum() > 20 and len(set(test_labels_np[mask].tolist())) > 1:
            c_auc = roc_auc_score(test_labels_np[mask], test_probs_np[mask])
            cf    = test_labels_np[mask].mean()
            print(f"    {chrom}: AUC={c_auc:.4f}  n={int(mask.sum()):>6,}  "
                  f"cancer_frac={cf:.3f}")
            per_chrom[chrom] = {
                "auc": float(c_auc), "n": int(mask.sum()), "cancer_frac": float(cf)}

    print("\n" + "=" * 60)

    np.save(os.path.join(args.save_dir, "test_probs.npy"), test_probs_np)
    results["training_setup"]["test_chroms"] = sorted(set(test_ds.chroms))
    results.update({
        "test_auc": test_auc,
        "test_average_precision": float(average_precision_score(test_labels_np, test_probs_np)),
        "test_acc": tm["acc"],
        "test_f1": tm["f1"],
        "test_precision": tm["precision"],
        "test_recall": tm["recall"],
        "per_chromosome": per_chrom,
    })
    write_results(args, results)


if __name__ == "__main__":
    main()

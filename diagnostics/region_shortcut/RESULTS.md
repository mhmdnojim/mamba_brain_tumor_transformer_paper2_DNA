# Region-annotation shortcut check (2026-12-15)

Question: do test positives and negatives differ by genomic region (exon / CDS), so that
annotation alone can classify them? Claim raised by an external AI review; checked independently.

Scripts (run from this folder, pass the project root):
- `python verify_region_shortcut.py <root>`: maps all 15,803 test rows back to genome
  positions via the JSONL records, looks them up in `diagnostics/tmp_matching/gencode.v46.annotation.gtf.gz`.
- `python basset_within_region.py <root>`: scores the local Basset checkpoints and reports AUROC inside region strata.

## 1. Region composition of the test set (window centre base)

| Feature | Positives | Negatives | AUROC of the flag alone |
|---|---|---|---|
| centre in exon (any GENCODE gene) | 99.22% | 15.66% | 0.9178 |
| centre in CDS (protein-coding sequence) | 97.44% | 3.71% | **0.9687** |
| centre in exon of a protein-coding gene | 97.60% | 12.19% | 0.9270 |
| centre in any gene body | 100.00% | 73.33% | 0.6333 |
| combined score 4·CDS + 2·exon + gene | | | **0.9767** |

Per chromosome (CDS flag / combined): chr19 0.9654 / 0.9739, chr22 0.9764 / 0.9835.
Best trained model (HyenaDNA): 0.9683. All mapping checks passed (15,803 / 15,803 rows, chromosomes agree).

## 2. Does a trained model use the shortcut? (Basset, local CPU)

| | Basset-small | Basset-full |
|---|---|---|
| Full test AUROC (matches paper) | 0.9446 | 0.9427 |
| Inside CDS only (7,700 pos / 293 neg) | **0.6629** | **0.6540** |
| Inside exons only (7,840 pos / 1,237 neg) | 0.8565 | 0.8497 |
| Outside CDS (202 pos / 7,608 neg) | 0.9006 | 0.8930 |
| Model score predicts "centre in CDS", negatives only | 0.9050 | 0.9101 |

Reading: when region is held fixed (both classes in CDS), Basset's AUROC falls from ~0.94 to ~0.66.
Among normal windows, Basset gives higher "cancer" scores to the coding ones (AUROC 0.91).
So Basset largely learned "is this coding DNA?". Mamba, HyenaDNA, Caduceus and Hybrid need the same
test on Colab (GPU kernels); save their test probabilities and reuse the strata code.

## Cause

Positives come from whole-exome sequencing (WXS), so nearly all sit in coding exons.
Negatives were matched only on chromosome + GC (04c "Path B"). 04c already supports
region-type matching with GENCODE ("Path C"), and `diagnostics/summary.md` recommended
matching on chromosome + GC + region type, but Path C was not used.

---

## How to re-run this (added 2026-12-15)

Three pieces now live in the repo:

| File | Purpose |
|---|---|
| `make_region_flags.py` | maps each test window to its genome position, looks it up in GENCODE, writes `test_region_flags.csv`. Needs the 51 MB GTF; already run, so normally you don't |
| `test_region_flags.csv` | 15,803 rows: `idx, chrom, pos, label, variant_type, in_cds, in_exon, in_pc_exon, in_gene`. ~640 KB, committed so Colab needs no GTF |
| `eval_region_strata.py` | scores models and reports AUROC inside region strata; writes `reports/region_shortcut_results.json` |
| `train.ipynb` Cells 17a / 17b | run the above in Colab and draw the figure |

Analysis only, no GPU and no model loading (uses whatever `reports/*_test_probs.npy` exist):

    python diagnostics/region_shortcut/eval_region_strata.py --no-score

In Colab, run notebook **Cell 17a** (scores all six models, ~10–20 min on an A100), then **Cell 17b** for the figure.

### Safety checks built into the evaluation
- A model is rebuilt from the training script that produced it, and the state dict is loaded
  **strictly**; a checkpoint that does not match its script is reported and skipped, never scored wrongly.
- The checkpoint's embedding row count is compared with the tokenizer's vocabulary size, so a
  model is never fed token ids from a different vocabulary.
- Dataset labels are checked against `test_region_flags.csv` row by row before anything is saved.

### Known blocker: Caduceus
`caduceus/train_caduceus.py` in this repo **cannot load** `checkpoints_caduceus/best_val.pt`.
The checkpoint's weights are named `caduceus.backbone.*` and `score.weight` with a 16-row
embedding (vocab 12 padded to 16); the committed script builds `backbone`/`head` with a 7-token
vocabulary. So the Colab run used a different, uncommitted version of that script. Either commit
the version that trained it, or pass `--script_caduceus <path to it>`. Until then Caduceus is
skipped by the evaluation.

### Verified locally (CPU, 2026-12-15)
`eval_region_strata.py` reproduces the published Basset numbers exactly, including per chromosome
(Basset-small full test 0.9446, chr19 0.9426, chr22 0.9492), which confirms the scoring path is
correct. Within CDS the same model scores 0.6629.

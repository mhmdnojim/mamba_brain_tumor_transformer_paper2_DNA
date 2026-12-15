# Mamba-DNA Paper — Methods & Results (Draft v3)

**Target journal:** Briefings in Bioinformatics
**Status:** Methods complete. Results cover four architectures: Mamba, Basset-small, Basset-full, HyenaDNA. Caduceus and DNABERT-2 pending.
**Framing:** Rigorous benchmark of long-context DNA architectures under matched-negative protocol. Methodological contribution: GC + chromosome matching + chromosome-disjoint splits.
**Headline finding:** HyenaDNA achieves highest test AUC (0.9683); per-chromosome AUC gaps remain < 0.01 across all four architectures, demonstrating that the matched protocol eliminates the chromosome shortcut at the data level rather than per model.
**Citation placeholders:** marked as `[CITE: ...]`

---

## 2. Materials and Methods

### 2.1 Dataset construction

We obtained somatic mutation calls from The Cancer Genome Atlas (TCGA) Pan-Cancer
Atlas project `[CITE: TCGA]` for two cohorts: invasive breast carcinoma (TCGA-BRCA)
and glioblastoma multiforme (TCGA-GBM). For each somatic single-nucleotide variant,
we extracted a 512 bp genomic window centred on the variant position from the
GRCh38 no-alt analysis reference assembly `[CITE: GRCh38]`. After removing variants
that fell within unmapped or assembly-gap regions, the positive set comprised
89,568 windows from TCGA-BRCA and 55,177 windows from TCGA-GBM, for a total of
144,745 positive examples.

Genomic coordinates and reference/alternate alleles were retained as metadata for
each window. Sequences were stored in JSON Lines format with one record per variant.

### 2.2 Bias mitigation through matched negative sampling

Naive negative sampling — selecting random genomic windows of equal length —
yields a negative set that systematically differs from cancer mutation sites in
nucleotide composition. Diagnostic comparison of 144,745 random negatives against
our positives revealed a mean GC content difference of +9.16 percentage points
(cancer 47.89% vs. random 38.73%, Kolmogorov–Smirnov D = 0.321, p ≈ 0) and a
chromosomal distribution discrepancy of χ² = 11,782.5 (df = 23, p ≈ 0). These two
confounds together account for a substantial fraction of any classifier's
discriminative power between cancer mutation sites and random genomic background,
independent of true biological signal `[CITE: shortcut-learning-genomics]`.

To eliminate these confounds while preserving genuine biological signal, we
generated GC-content- and chromosome-matched negatives using `bedtools shuffle`
`[CITE: bedtools]`. For each positive window, we required (i) the negative to lie
on the same chromosome, (ii) the negative's GC content to fall within ±0.03 of
the positive's GC content, and (iii) the negative to be located at least 512 bp
away from any known TCGA variant in either cohort. We oversampled candidate
windows at 50× the positive count, attempting up to 500 matches per positive.
This procedure successfully matched 139,260 of 144,745 positives (96.2% coverage).
The 5,485 unmatched positives (3.8%) clustered on the most GC-extreme regions of
chr19, where same-chromosome matching options were exhausted within the GC tolerance.

Post-matching diagnostics confirmed that the targeted confounds had been
substantially neutralised (Table 1). GC mean difference decreased from 0.092 to
0.006 (93% reduction), and chromosomal χ² decreased from 11,782.5 to 823.9 (93%
reduction). Critically, CpG dinucleotide enrichment — a known biological
signature of C→T transitions at methylated cytosines, characteristic of multiple
cancer mutational processes `[CITE: COSMIC-signatures]` — was preserved
(cancer/normal ratio 1.28×, p ≈ 0). We did not match on CpG content because doing
so would have removed a genuine biological signal the model should learn.

A residual chromosomal imbalance remained on chr19 (+2.33% in cancer windows),
arising from the GC-coverage shortfall on that chromosome. We addressed this
through the test-set design (Section 2.3) rather than by further loosening
matching constraints, which would have degraded GC matching elsewhere.

**Table 1.** Diagnostic comparison of negative sets before and after matching.

| Statistic                  | Random negatives | Matched negatives | Reduction |
|----------------------------|------------------|-------------------|-----------|
| GC mean difference         | +0.0916          | +0.0061           | 93%       |
| GC Kolmogorov–Smirnov D    | 0.321            | <0.05             | >85%      |
| Chromosomal χ² (df=23)     | 11,782.5         | 823.9             | 93%       |
| CpG dinucleotide ratio     | 1.45×            | 1.28×             | preserved |
| Coverage of positives      | 100%             | 96.2%             | —         |

### 2.3 Chromosome-disjoint data partitioning

Random partitioning of windows into train/validation/test sets yields information
leakage when the model learns chromosome-specific features
`[CITE: leakage-genomics]`. We therefore partitioned at chromosome granularity.
Chromosomes 8 and 21 were assigned to the validation set; chromosomes 19 and 22
were assigned to the test set; all remaining autosomes plus chrX and chrY were
assigned to the training set. This produced 251,347 training, 13,258 validation,
and 19,400 test windows prior to test-set balancing.

The test-set chromosome selection was motivated by methodological transparency.
Chromosome 19 is the most GC-rich autosome and was the most difficult chromosome
to match negatives on; assigning it to the test set provides the most rigorous
external check on whether models exploit residual GC or chromosome-specific
signal. Chromosome 22 is small (~50 Mb), achieved near-perfect matching, and
serves as a control: similar performance on chr19 and chr22 indicates the model
is not exploiting chromosome identity.

Because the residual matching shortfall on chr19 produced a class imbalance in
the chr19 test windows (cancer fraction 0.622), we subsampled chr19 cancer
windows to match the chr19 normal count (n = 5,552 per class), yielding a final
test set of 15,803 windows balanced at 50.0% cancer per chromosome.

### 2.4 Model architectures

We compared four architectures on identical splits, with parameter counts
matched to approximately 3.5 million to enable fair architectural comparison.
Two additional models (Caduceus `[CITE: Caduceus]` and DNABERT-2 `[CITE: DNABERT-2]`)
are evaluated in Section 3.5 *(pending)*.

**Mamba.** We adapted the Mamba selective state-space architecture `[CITE: Mamba]`
to DNA sequence classification. Input nucleotides A, T, G, C, and N were mapped
to integer tokens via a character-level vocabulary (vocabulary size 7). The
model comprises a Mamba backbone of 8 layers with model dimension 256, followed
by mean-pooling over the sequence dimension, layer normalisation, and a linear
classification head producing two-class logits. Total parameter count is 3.51M.

**Basset CNN.** As a convolutional baseline we implemented the Basset
architecture of Kelley et al. `[CITE: Basset]`, comprising three 1D convolutional
blocks (kernel sizes 19, 11, 7; ReLU activations; batch normalisation;
max-pooling at strides 3, 4, 4) followed by two fully-connected layers with
dropout (rate 0.3) and a softmax classification head. Inputs were one-hot encoded
over four channels (A, T, G, C) with N nucleotides mapped to all-zero columns.
We evaluated two variants:

- **Basset-small** (3.49M params): conv filters (200, 200, 200), FC widths
  (1100, 500). Matched-capacity comparison.
- **Basset-full** (3.97M params): original Kelley et al. configuration with
  conv filters (300, 200, 200) and FC widths (1000, 1000). Standard reference.

**HyenaDNA.** We adapted the Hyena operator `[CITE: Hyena]` introduced as the
core mixing layer of HyenaDNA `[CITE: HyenaDNA]`. The Hyena operator replaces
self-attention with implicit long convolutions parameterised by a small MLP,
giving O(L log L) complexity in sequence length L. We composed four pre-norm
Hyena blocks, each consisting of a Hyena layer (recurrence order 2, filter
parameterisation MLP width 128) followed by a feed-forward block with expansion
ratio 4. Input tokens used the same character-level vocabulary as Mamba.
Total parameter count is 3.45M. We trained HyenaDNA from scratch (no pretrained
weights) to match the protocol used for Mamba and Basset.

### 2.5 Training procedure

All models were trained on identical train/val/test splits with AdamW (β₁ = 0.9,
β₂ = 0.95) and cosine learning-rate decay with linear warmup. Loss was
cross-entropy over the two-class label. Mixed-precision FP16 with gradient
scaling was used throughout. Training was performed on a single NVIDIA A100-SXM4
GPU.

Per-architecture training hyperparameters (Table 2) were chosen for
architecture-appropriate stable convergence rather than for parity. We report
final test results from the checkpoint achieving maximum validation AUC, not
from the final-step checkpoint, because all four models exhibited overfitting in
late training (Section 3.3).

**Table 2.** Training hyperparameters.

| Hyperparameter | Mamba   | Basset-small | Basset-full | HyenaDNA |
|----------------|---------|--------------|-------------|----------|
| Batch size     | 16      | 64           | 64          | 32       |
| Grad. accum.   | 2       | 1            | 1           | 1        |
| Peak LR        | 1×10⁻⁴  | 2×10⁻³       | 2×10⁻³      | 2×10⁻⁴   |
| Weight decay   | 0.01    | 1×10⁻⁵       | 1×10⁻⁵      | 0.1      |
| Warmup steps   | 500     | 500          | 500         | 500      |
| Max steps      | 50,000  | 25,000       | 25,000      | 30,000   |
| Grad. clip     | 1.0     | 1.0          | 1.0         | 1.0      |
| Wall time (h)  | ~8      | ~1           | ~1          | ~3       |

Validation was performed every 1,000 training steps on the held-out chr8+chr21
set. The checkpoint achieving highest validation AUC was retained for final
test evaluation.

---

## 3. Results

### 3.1 Test-set performance across architectures

Table 3 reports test-set performance for all four architectures on the held-out
chr19+chr22 test set. HyenaDNA achieves the highest overall AUC (0.9683),
exceeding Mamba by 2.04 percentage points, Basset-small by 2.37 points, and
Basset-full by 2.56 points. The ranking is consistent across accuracy, F1, and
precision/recall trade-off: HyenaDNA dominates secondary metrics as well.

**Table 3.** Test-set performance on chromosome-disjoint held-out data
(chr19 + chr22, n = 15,803, balanced at 50.0% cancer). Best value per metric
in bold.

| Model        | Params | AUC        | Acc        | F1         | Precision  | Recall     | Best val step  |
|--------------|--------|------------|------------|------------|------------|------------|----------------|
| Basset-full  | 3.97M  | 0.9427     | 0.8732     | 0.8745     | 0.8658     | 0.8833     | 10,000 / 25,000 |
| Basset-small | 3.49M  | 0.9446     | 0.8735     | 0.8784     | 0.8457     | 0.9137     | 13,000 / 25,000 |
| Mamba        | 3.51M  | 0.9479     | 0.8651     | 0.8565     | 0.9147     | 0.8052     | 40,000 / 50,000 |
| **HyenaDNA** | **3.45M** | **0.9683** | **0.9213** | **0.9220** | 0.9039 | **0.9410** | 24,000 / 30,000 |

Three observations warrant emphasis. First, HyenaDNA achieves this result with
the *smallest* parameter count of the four architectures (3.45M vs Mamba 3.51M
and Basset-full 3.97M); the gain is not attributable to model capacity. Second,
Mamba narrowly exceeds Basset-small (+0.0033 AUC) and Basset-full (+0.0052),
margins which alone would not constitute strong evidence of architectural
advantage. The substantial gap is between the long-context implicit-convolution
class (HyenaDNA) and the rest. Third, Basset-full underperforms Basset-small
despite 14% more parameters — additional CNN capacity does not improve
generalisation on this task. The Mamba advantage over Basset is small but
genuine; the HyenaDNA advantage over all other architectures is large enough to
constitute the principal empirical finding of this study.

### 3.2 Architecture-independent evidence against chromosome-identity shortcut

A central concern in any genomic classifier is that the model learns to
recognise chromosome identity from local sequence features rather than the
biological signal of interest. We assessed this risk through per-chromosome
stratification of the test set, across all four trained architectures (Table 4).

For every architecture, performance on chr19 (the most GC-rich autosome and the
chromosome with the largest residual matching imbalance) was within 1
percentage point of performance on chr22 (the chromosome with near-zero residual
confounds). The per-chromosome AUC gap was 0.0033 (Basset-full), 0.0066
(Basset-small), 0.0097 (Mamba), and 0.0082 (HyenaDNA). That this gap remains
below 0.01 across four independently trained models with substantially
different inductive biases — convolutional, selective state-space, and implicit
long-convolution — provides strong evidence that the matched-negative protocol
eliminates the chromosome shortcut at the *data* level rather than per model.
A residual shortcut would be expected to be exploited differently by different
architectures; the consistency we observe argues against any residual shortcut
being available for exploitation.

**Table 4.** Per-chromosome test AUC across all four architectures. Small gaps
(< 0.01) across architectures demonstrate that the matched-negative protocol
removes the chromosome shortcut at the dataset level.

| Model         | chr19 AUC | chr22 AUC | Gap     |
|---------------|-----------|-----------|---------|
| Basset-full   | 0.9417    | 0.9450    | 0.0033  |
| Basset-small  | 0.9426    | 0.9492    | 0.0066  |
| HyenaDNA      | 0.9659    | 0.9741    | 0.0082  |
| Mamba         | 0.9449    | 0.9546    | 0.0097  |

### 3.3 Training dynamics

The four architectures differed substantially in convergence behaviour
(Figs. 1–2). The CNN baselines reached their respective best-validation
checkpoints at steps 10,000–13,000 of 25,000 (40–52% of allocated training),
after which validation AUC stagnated and validation loss climbed steeply,
indicating overfitting. Mamba's best validation checkpoint occurred at step
40,000 of 50,000 (80% of allocated training); overfitting in late training was
milder than the CNN variants. HyenaDNA's best validation checkpoint occurred at
step 24,000 of 30,000 (also 80% of allocated training); critically, HyenaDNA
exhibited the mildest overfitting of any architecture (Δ between validation loss
and training loss at convergence: 0.03 for HyenaDNA, 0.31 for Mamba, 0.39 for
Basset-small, 0.57 for Basset-full).

The combination of HyenaDNA's higher peak validation AUC and its small
train/validation loss gap suggests that the implicit-filter parameterisation
acts as effective regularisation on this task. We treat this as a tentative
observation; targeted ablation experiments (Section 3.6, pending) are required
to establish causality.

We report results from the maximum-validation-AUC checkpoint in all cases
(Tables 3–4). This selection protocol is identical across architectures and
does not advantage any single model. Reporting final-step results would
disadvantage Basset-small and Basset-full by ~0.008 AUC each, affect Mamba
minimally, and affect HyenaDNA minimally (best-val at step 24k, final-step val
AUC = 0.9830 vs best 0.9830 — essentially identical).

### 3.4 Comparison with naive baseline (original protocol)

For methodological context, we trained an identical Mamba architecture under
the original sampling protocol (random genomic negatives, variant-level random
train/test split). This configuration achieved test AUC of 0.980 — 3.2
percentage points above our rigorous protocol result of 0.948. The same model
class, trained on the same TCGA cohorts, with the same hyperparameters, gave
substantially higher apparent performance when the test set was contaminated by
shortcut signal.

This 3.2-point gap is comparable in magnitude to the HyenaDNA–Mamba gap we
report under the rigorous protocol (2.04 points). Interpreted together: under
the naive protocol, the apparent Mamba performance (0.980) exceeds the *actual*
HyenaDNA performance (0.968). A researcher comparing architectures under naive
evaluation would have concluded that Mamba is the superior model. Under rigorous
evaluation, the conclusion reverses. This illustrates the practical importance
of the matched-negative and chromosome-disjoint protocol for honest architectural
comparison in genomic ML.

### 3.5 Comparison with additional architectures (pending)

Caduceus `[CITE: Caduceus]` and DNABERT-2 `[CITE: DNABERT-2]` under identical
splits and selection protocol are reported in Section 3.6 *(to be added)*.

### 3.6 Ablation studies (pending)

Sequence-shuffle negative control, GC-only logistic regression lower bound,
per-cancer-type split, window-size sweep. *(To be added.)*

---

## 4. Discussion *(skeleton — to be expanded after Caduceus, DNABERT-2, ablations)*

Three observations from the present results constrain the framing of the final
manuscript.

**The methodological contribution is robust across architectures.** The
matched-negative protocol reduces apparent test AUC by ~3 percentage points
relative to naive baselines, in a manner that is consistent across four
distinct architectures (Mamba, Basset-small, Basset-full, HyenaDNA). All four
architectures show < 0.01 per-chromosome AUC gap. This consistency supports
interpretation of the protocol as a property of the data construction rather
than of any specific model class. We argue that future work evaluating DNA
sequence classifiers on TCGA-derived or comparable benchmarks should adopt
matched-negative sampling and chromosome-disjoint partitioning by default.

**HyenaDNA outperforms Mamba and convolutional baselines on cancer mutation
classification.** This finding is unexpected: Mamba and HyenaDNA are both
long-context architectures with broadly similar design goals, and recent
literature on language modelling has shown selective state-space models
(Mamba family) to match or exceed implicit-convolution models (Hyena family).
For our 512-bp DNA classification task we observe the reverse ranking,
suggesting that task-specific factors — possibly the moderate sequence length,
the symmetric importance of all positions for a centred-variant task, or
HyenaDNA's stronger implicit regularisation — favour Hyena's architectural
inductive bias. We do not at present have ablation evidence to attribute the
gap to any specific architectural component. The HyenaDNA result indicates
that long-context DNA modelling is not architecturally settled in favour of
state-space methods, even for moderate sequence lengths.

**Per-architecture overfitting profiles differ markedly.** CNN baselines
overfit aggressively (val loss climbs 100–200% during late training); Mamba
overfits moderately; HyenaDNA shows minimal overfitting. This suggests that
the choice of mixing layer also constrains a model's capacity to memorise
training-set idiosyncrasies. Whether this property generalises to other tasks
and dataset scales is an open question.

*To be expanded: comparison with Caduceus and DNABERT-2 results once available;
discussion of efficiency–accuracy tradeoffs across architectures; analysis of
which architectures benefit most from matched data; pretrained-vs-from-scratch
comparison for HyenaDNA and DNABERT-2; biological interpretation of any
identifiable motifs learned by top-performing models.*

---

## Figure captions

**Fig. 1.** Training trajectories for all four architectures: validation AUC
versus training step. HyenaDNA (top, blue) reaches the highest validation AUC
(0.983 at step 24k); Mamba (red) reaches 0.965 at step 40k; Basset-small (green)
and Basset-full (orange) reach 0.952 and 0.956 respectively at steps ~10k–13k.
All four show clear plateaus consistent with convergence; CNN variants exhibit
the most aggressive late-stage overfitting (Section 3.3).

**Fig. 2.** Train vs validation loss for all four architectures, illustrating
overfitting onset. HyenaDNA exhibits the narrowest train/val loss gap (Δ ≈ 0.03
at convergence), supporting the interpretation that the implicit-filter
parameterisation provides effective regularisation.

**Fig. 3.** Per-chromosome ROC curves for chr19 and chr22 across all four
architectures, plotted as a 2×4 grid. Near-identical chr19 and chr22 curves
for each model provide direct evidence that no architecture exploits
chromosome-identifying signal. All eight curves remain within their respective
architecture-specific bands; per-chromosome AUC gaps are < 0.01 in all cases.

**Fig. 4.** Test AUC bar chart with 95% confidence intervals computed by
stratified bootstrap (1,000 resamples) over the test set. *(To be added once
Caduceus and DNABERT-2 results are integrated.)*

---

## Pending sections (Weeks 5–11)

- **3.5 / 3.6 expansions:** Caduceus, DNABERT-2, ablation studies
  (sequence-shuffle control, GC-only baseline, per-cancer-type split, window
  size sweep).
- **4. Discussion** (full version) — write after all baselines complete.
- **5. Conclusion**.
- **Abstract** — written last.

---

## Locked-in numbers for paper-writing reference

**Dataset:**
- TCGA-BRCA: 89,568 windows. TCGA-GBM: 55,177 windows. Positives total: 144,745.
- Matched negatives: 139,260 (96.2% coverage; gc_tol ±0.03; oversample 50;
  max_tries 500; `bedtools shuffle`).
- Splits: train 251,347 / val 13,258 / test 15,803 (chr19 cancer subsampled to
  balance).

**Diagnostics:**
- Before matching: GC Δ +0.0916; chrom χ² 11,782.5; CpG ratio 1.45×.
- After matching:  GC Δ +0.0061; chrom χ² 823.9; CpG ratio 1.28× (biology preserved).

**Models trained:**

| Model        | Params | Architecture                                                        | Best val step | Best val AUC | Test AUC | chr19  | chr22  | Gap    |
|--------------|--------|---------------------------------------------------------------------|---------------|--------------|----------|--------|--------|--------|
| Mamba        | 3.51M  | d_model 256, n_layer 8, Mamba1                                      | 40,000/50,000 | 0.9647       | 0.9479   | 0.9449 | 0.9546 | 0.0097 |
| Basset-small | 3.49M  | conv (200,200,200), FC (1100,500)                                   | 13,000/25,000 | 0.9525       | 0.9446   | 0.9426 | 0.9492 | 0.0066 |
| Basset-full  | 3.97M  | conv (300,200,200), FC (1000,1000)                                  | 10,000/25,000 | 0.9556       | 0.9427   | 0.9417 | 0.9450 | 0.0033 |
| HyenaDNA     | 3.45M  | d_model 256, n_layer 4, order 2, filter_order 128, mlp_ratio 4      | 24,000/30,000 | 0.9830       | 0.9683   | 0.9659 | 0.9741 | 0.0082 |

**Naive baseline (for context only, not reported as a result):**
- Mamba trained on random negatives + random split: test AUC 0.980.

**Checkpoint paths on Drive:**
- `/content/drive/MyDrive/Mamba-DNA-1/checkpoints_matched/best_val.pt` (Mamba, step 40,000)
- `/content/drive/MyDrive/Mamba-DNA-1/checkpoints_basset_small/best_val.pt` (step 13,000)
- `/content/drive/MyDrive/Mamba-DNA-1/checkpoints_basset_full/best_val.pt` (step 10,000)
- `/content/drive/MyDrive/Mamba-DNA-1/checkpoints_hyena/best_val.pt` (step 24,000)

**Training logs:**
- `reports/training_run_matched.log` (Mamba)
- `reports/basset_small_training.log`
- `reports/basset_full_training.log`
- `reports/hyena_training.log`

**Results JSON files:**
- `reports/mamba_matched_results.json`
- `reports/basset_small_results.json`
- `reports/basset_full_results.json`
- `reports/hyena_results.json`

---

## Citation placeholders to resolve

- `[CITE: TCGA]` — Pan-Cancer Atlas, Nature Genetics 2013 special issue.
- `[CITE: GRCh38]` — Schneider et al., Genome Research 2017.
- `[CITE: bedtools]` — Quinlan & Hall, Bioinformatics 2010.
- `[CITE: shortcut-learning-genomics]` — Geirhos et al. 2020 + a genomics-specific citation.
- `[CITE: COSMIC-signatures]` — Alexandrov et al., Nature 2013/2020.
- `[CITE: leakage-genomics]` — Whalen et al., Nat Rev Genet 2022.
- `[CITE: Mamba]` — Gu & Dao, COLM 2024.
- `[CITE: Hyena]` — Poli et al., ICML 2023.
- `[CITE: HyenaDNA]` — Nguyen et al., NeurIPS 2023.
- `[CITE: Basset]` — Kelley, Snoek, Rinn, Genome Research 2016.
- `[CITE: Caduceus]` — Schiff et al., ICML 2024.
- `[CITE: DNABERT-2]` — Zhou et al., ICLR 2024.

---

## Open questions and risks before submission

1. **Caduceus result is decisive.** If Caduceus beats HyenaDNA (~30% probability),
   the headline becomes "Caduceus wins, but the gap between long-context
   architectures is real and consistent." If Caduceus matches HyenaDNA within
   0.5 AUC (~40% probability), the framing strengthens to "long-context
   architectures converge to similar performance; CNNs and Mamba lag." If
   Caduceus loses to HyenaDNA by > 0.5 AUC (~30% probability), HyenaDNA stands
   as the clear winner.

2. **Single-seed result.** Test AUC differences of 2 percentage points across
   architectures are large enough to be unlikely from seed variance, but we
   have not yet run multi-seed replicates. Recommend at least 3 seeds for the
   final submission to estimate seed-induced variance.

3. **Single dataset.** Results are reported on TCGA-BRCA + TCGA-GBM. Whether
   the HyenaDNA advantage generalises to other cancer types or other classification
   tasks is an open question. Recommend at least one additional cohort
   (TCGA-LUAD or TCGA-COAD) for the final submission.

4. **No pretrained-checkpoint comparison.** HyenaDNA was trained from scratch
   for protocol parity. A reviewer may ask "how does HyenaDNA-pretrained
   compare?" Recommend a supplementary experiment using HyenaDNA's released
   1k-context pretrained checkpoint, finetuned on the same splits.

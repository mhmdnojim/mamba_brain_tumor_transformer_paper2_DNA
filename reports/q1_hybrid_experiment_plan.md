# Hybrid experiments for the Q1 submission

**Research question.** Does a learned combination of the central position and its flanking sequence improve discrimination of recorded somatic sites from comparable controls?

On the original test set, coding annotation alone gives 0.9687 AUROC. Within coding regions, Basset-small gives 0.6629 and a rule based only on whether the center is G or C gives 0.6368. The paired genomic-block interval for the difference is −0.0244 to +0.0739. This is an exploratory comparison of fixed predictions on two chromosomes, with 293 coding controls.

## Evaluation design

1. Preserve the original split for the sampling-bias analysis. Create a separately versioned comparison where both classes come from similarly sequenced regions with comparable mutation callability and coding status. Keep chromosome and GC matching. A coding-only subset without coverage information is a sensitivity analysis. Use unique sites as the primary unit or report the effect of retaining recurrent sites separately.
2. On the same splits, compare a central-base rule, trinucleotide logistic regression, Basset, HyenaDNA, a reproducible Caduceus or a pretrained DNA Transformer, and the Hybrid ablations below. Report from-scratch and pretrained comparisons separately. Keep the tuning budget comparable and select checkpoints on validation.
3. Predefine the primary comparison of gated versus fixed pooling, use at least three seeds, and report paired genomic-block intervals on an untouched chromosome split or independent cohort. Include AUROC, average precision, class prevalence and compute costs. Report BRCA and GBM separately where their sample sizes support it.

## Model comparisons

| Variant | What it tests |
|---|---|
| Mean pooling | Original Hybrid readout |
| Center-only pooling | Whether the contextual feature at the labelled position is sufficient |
| Fixed 50:50 blend | Whether the two representations help when given equal weight |
| Learned gate | Whether adapting the weights by example and channel adds value |
| Attention disabled | Whether the attention block helps under the same trainer |
| Reverse-complement averaging | Whether strand consistency improves performance at the cost of two passes |

The gate adds 768 parameters at width 256. It starts at the fixed blend. Keep the backbone and optimizer updates identical when testing pooling. Compare attention and strand averaging one at a time after the pooling comparison. Report runtime as well as parameter count. Keep the simplest model that performs comparably on the revised evaluation.

Hybrid Transformer–Mamba DNA models already exist, and gated attention has separate precedent. The implemented gate acts on the classifier readout. A contribution would be a reproducible improvement under comparable controls, or evidence that hybrid architecture gains depend on how controls are selected. [HybriDNA](https://arxiv.org/abs/2502.10807) · [Gated Attention](https://proceedings.neurips.cc/paper_files/paper/2025/hash/904e89bb4e632e75fb47f093b620b257-Abstract-Conference.html)

## Run and verify

Cell 16d in [train.ipynb](../train.ipynb) previews a validation-only run. Use Cell 3b with the updated checkout, point `SPLITS` at a versioned dataset, and select the pooling variant and seed. The 100-update default is a software check. Select a common budget and use separate run directories for the scientific comparison.

Use Cells 17a and 17b with the original saved test split for the retrospective diagnostic. A checkpoint labelled step 33,000 contains step 25,000, so the published Hybrid value of 0.9545 remains provisional. Recover the original Caduceus trainer and tokenizer to reproduce that score. For the central-base comparison run `python diagnostics/region_shortcut/compare_center_baseline.py`.

The local CPU checks cover checkpoint compatibility, pooling gradients, reverse-complement alignment and resuming the trainer. GPU training and performance on revised controls remain pending.

# What the Feng et al. benchmark offers the Mamba-DNA study

This review compares the supplied [Feng et al. article](https://doi.org/10.1038/s41467-025-65823-8) in *Nature Communications* with the 19-page supervisor draft v5 and the subsequent local diagnostics. Page numbers refer to the supplied PDFs. The recommendations below are proposed work. The current results are identified separately.

## Editorial assessment

Feng et al. ask which pretrained representations transfer across tasks and how researchers should extract them. Their most transferable decision comes early in the Results. They test the choice of pooling before interpreting model rankings. That decision could change a reader's analysis even if the reader never uses the top-ranked model.

Your study has an analogous decision with larger consequences for interpretation. Which genomic locations count as plausible controls for a recorded somatic site? Lead with the evidence that this choice matters. Then test whether a position-aware Hybrid adds information after controlling for genomic location and simple sequence composition.

**Suggested title** — *How control-site selection affects DNA sequence benchmarks for somatic mutation sites in breast cancer and glioblastoma*

## Comparison of methods

| Question | Feng et al. | Your evidence and recommended adaptation |
|---|---|---|
| What is evaluated? | Five pretrained models across 57 sequence classification datasets, plus expression, variant effects and TAD analysis (pp. 1–2). | Your v5 uses one pooled BRCA/GBM task. Report both cohorts separately with cohort-appropriate controls. Distinguish these analyses from independent external validation. |
| What is learned? | Classification uses frozen features and a supervised downstream classifier. They examine several classifiers and use random forests extensively (pp. 3, 9, 13). | Your encoders train end to end. Keep this as the main comparison. A separate frozen-embedding panel with a common classifier would address transfer. Give the two regimes distinct labels. |
| What does pooling test? | Mean, maximum and summary-token pooling. Mean significantly beats both alternatives on 35 of 52 binary tasks for HyenaDNA and 37 for Caduceus-Ph (p. 2). | Preserve the mean baseline. A center position carries a known coordinate and has a different function from a summary token. Compare center, mean, equal blend and learned gate. Add max pooling if directly testing their pooling pattern. Your Caduceus-PS differs from their Ph variant. |
| How are splits chosen? | Many sequence datasets use 70/30 random splits. Incomplete coordinates prevent uniform chromosome holdouts (p. 13). The variant analysis uses three outer chromosome groups and four inner chromosome folds (p. 14). | Retain chromosome separation. Rotate outer chromosome groups for the main comparison. Use a fixed inner validation group for costly runs if full nesting is impractical. Disclose this simplification. |
| What do the labels mean? | Their variant analysis uses alternate-minus-reference embeddings. QTL controls are matched to plausible alternatives (pp. 13–14). | You classify reference windows centered on reported sites versus sampled locations. Report this endpoint explicitly. Allele-effect prediction would require a different research question and corresponding labels. |
| How is uncertainty handled? | Paired AUROCs are compared with DeLong tests at 0.01 in the classification analysis (p. 13). | Repeated and overlapping windows create dependence. Use paired genomic-block resampling, preserve matching groups where appropriate, and report seed variation separately. Predefine the primary comparison and adjust secondary tests for multiplicity. |
| What is the cost? | Figure 4 reports embedding time across lengths at a fixed batch size and GPU (pp. 9, 15). | At 512 bp report training GPU-hours, peak memory, examples per second and inference latency with hardware, precision and batch size. Include both passes for strand averaging. |
| Can readers reproduce it? | The authors share processed datasets with a stated exception, methods, supplementary details and code (p. 15). | Provide split manifests, versioned input identifiers, exact settings, tokenizer, seeds and predictions linked to row IDs where permitted. Verify reproduction from a clean checkout. |

### Where the published study has limits

The classification datasets differ in how controls were generated. A broad benchmark can reveal patterns across those datasets while leaving the reason for a specific score uncertain. Random splits also answer a different generalization question from predicting unseen chromosomes. A common downstream classifier improves consistency but measures what that classifier can extract. An end-to-end CNN and a frozen encoder receive different opportunities to adapt. The authors discuss these limitations on pp. 9–10 and 12–13. Their results support mean pooling as a credible baseline in your study. Whether it is optimal for a centered site remains open.

## A comparison that would strengthen your paper

Keep the same eligible positive sites and chromosome partitions across conditions wherever possible. Report exclusions, coverage of eligible sites and characteristics of unmatched positives. If a common subset is needed, show the effect of restricting to that subset before changing controls.

| Training controls | Evaluation controls | Question answered |
|---|---|---|
| Original chromosome and GC matching | Original | Can the historical result be reproduced? |
| Original | Revised | How well does the existing classifier transfer to comparable controls? |
| Revised | Original | How sensitive is the original benchmark to the training distribution? |
| Revised | Revised | How well do models separate comparable sites under the intended protocol? |

For the revised comparison, select controls from sites with comparable opportunity to detect mutations, including coverage and coding status. Use documented capture targets as a proxy when detailed coverage is unavailable and disclose the limitation. Report a separate sensitivity analysis matching central trinucleotides. That changes the question to how much information remains beyond immediate local context. Avoid interpreting this stricter analysis as the total contribution of sequence context.

Begin with central G/C, a training-fitted trinucleotide model, Basset-small, HyenaDNA and the Hybrid. Use the same optimizer-update budget for the Hybrid variants. The primary model comparison is the learned gate versus the equal blend under revised controls. Compare the best validation-selected version against the strongest reproducible alternative on untouched data. Report the full comparison even if the gate adds little. A ranking reversal requires both models under both protocols and uncertainty on the change in their relative performance.

## Manuscript structure and figures

Feng et al. move from the introduction into results, discussion, limitations and detailed methods. For your target journal, the results can follow the same argument while retaining the conventional Methods section in v5.

| Section | Main point | Evidence to show |
|---|---|---|
| Abstract | State the task, control-selection problem, primary comparison and measured effects. | Keep planned results out of the abstract. |
| Introduction | Explain why a recorded mutation site reflects both sequence context and where mutations could be observed. | End with two questions about control selection and pooling. |
| Methods | Define the unit of analysis, cohort inclusion, matching, splits, models, budgets and estimators. | Figure 1 shows both classes from source to evaluation. Table 1 shows counts by distinct site, cohort and split. |
| Results 1 | How separable are labels using annotation alone? | Figure 2 shows coding and exon proportions before and after revised matching. |
| Results 2 | How much performance survives a change of controls? | Figure 3 shows paired model results for the four comparisons above with intervals. Label restricted-subset results separately. |
| Results 3 | Does a learned gate help beyond simple pooling? | Table 2 compares mean, center, fixed and gated pooling at equal budgets. Test attention and orientation separately. |
| Results 4 | How stable and efficient are the findings? | Figure 4 shows cohort and chromosome estimates. Table 3 reports compute costs and prediction quality. |
| Discussion and limitations | Give practical advice on control selection, then discuss pooling, assay coverage, recurrence and transfer. | Move long training curves and hyperparameter grids to the supplement. |
| Availability | State exactly what was released and how to reproduce each figure. | Include a tested link and version identifier for each public artifact. |

## Suggested replacement text for the current Results

The balanced test set comprised 7,902 windows centered on recorded somatic sites and 7,901 sampled controls. The central position overlapped a GENCODE v46 coding sequence in 7,700 positive windows (97.44%) and 293 controls (3.71%). A binary indicator of coding status achieved an AUROC of 0.9687. This diagnostic used external annotation and quantified a difference in label composition. Basset-small achieved an AUROC of 0.9446 across all test windows and 0.6629 among windows centered in coding sequence. Within this subset, a central G/C indicator achieved 0.6368. The paired difference was 0.0261, with an exploratory 95% interval of −0.0244 to 0.0739 from 5,000 resamples of 1 Mb genomic blocks within chromosomes. These estimates condition on the saved predictions and the two test chromosomes. Restricting the evaluation changes the sites represented, so the observed decline cannot be attributed entirely to coding status.

## Revisions to supervisor draft v5

- **Pages 1, 3, 10, 13 and 17.** Replace claims of eliminating shortcuts with measured differences in GC, chromosomal composition and coding status. Similar AUROCs across chromosomes can coexist with the same bias on each chromosome.
- **Page 4.** Correct the SNV-only description. The source includes 137,383 single-nucleotide records, 5,355 deletions, 2,003 insertions and 4 ONPs. Define a primary SNV analysis or disclose the mixed endpoint.
- **Pages 11–14.** Remove the ranking reversal claim. Only Mamba has a reported result under both original protocols. Avoid attributing cross-model differences to bidirectionality or reverse-complement sharing without controlled comparisons.
- **Pages 17–19.** Replace planned experiments and placeholder references with completed work and citations. Verify the Hybrid checkpoint step and recover the Caduceus training implementation before using those runs as reproducible baselines.

**Local evidence** — [Region results](region_shortcut_results.json), [central-base comparison](../diagnostics/region_shortcut/compare_center_baseline.py), [Hybrid experiment plan](q1_hybrid_experiment_plan.md).

**Resources reported by Feng et al.** — [Benchmark code](https://github.com/ChongWuLab/dna_foundation_benchmark) and [processed datasets](https://huggingface.co/datasets/hfeng3/dna_foundation_benchmark_dataset).

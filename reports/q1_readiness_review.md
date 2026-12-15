# Q1 submission review of the TCGA DNA benchmark

15 December 2026  ·  Research assessment for the author

**Recommendation — continue the project and hold submission.** The strongest contribution is a study of how the choice of control sites affects comparisons of DNA models. The present results support a performance comparison on a particular dataset. They cannot establish mutation susceptibility, clinical diagnosis or the superiority of a model family.

The intended journal, *Briefings in Bioinformatics*, [reports a 2025 impact-factor rank of 6/67 in Mathematical & Computational Biology](https://academic.oup.com/bib/pages/about), within the top quartile. Its [author guidelines](https://academic.oup.com/bib/pages/author-guidelines) welcome independent comparisons and reproducible benchmarks. A paper that demonstrates a specific source of bias and shows readers how to measure it would fit that scope. Publication would depend on the evidence and review.

## The most important result

I checked all **15,803 test windows** against the local GENCODE v46 annotation. A simple rule scores each site as 1 if its central position lies in a coding sequence (CDS) of any annotated transcript and 0 otherwise. This uses external annotation and requires no training.

| Test population | Positive sites in CDS | Control sites in CDS | CDS rule AUROC | HyenaDNA AUROC, reported |
|---|---:|---:|---:|---:|
| Full test | 7,700 / 7,902 (97.44%) | 293 / 7,901 (3.71%) | **0.9687** | **0.9683** |
| Chromosome 19 | 5,408 / 5,552 | 240 / 5,552 | 0.9654 | 0.9659 |
| Chromosome 22 | 2,292 / 2,350 | 53 / 2,349 | 0.9764 | 0.9741 |
| One row per distinct position | 7,372 / 7,571 | 293 / 7,901 | 0.9683 | Unavailable |
| Only sites in annotated exons | 7,700 / 7,840 | 293 / 1,237 | 0.8726 | Unavailable |

**Why this matters.** A model could obtain a high score by recognizing the kinds of regions represented in the mutation catalog. Holding out chromosomes and matching overall GC content leave this distinction intact. Even restricting the existing test to exons leaves a substantial coding imbalance. The [GDC description of masked mutation files](https://docs.gdc.cancer.gov/Data/File_Formats/MAF_Format/) documents filtering of calls, including a non-exonic filter at one stage. A randomly sampled genomic site may never have had the same opportunity to yield a reported mutation.

These are exploratory checks of the label distribution. The networks used DNA sequences. The annotation rule does **not** show what they learned, prove that it outperforms HyenaDNA, or quantify how much AUROC will change with new controls.

## What the project supports

- **Scale and separation.** The BRCA and GBM source files contain 144,745 positive records across 1,339 patients and 135,437 distinct positions. I found no exact sequence or reverse-complement matches across training, validation and test splits. This is a genuine strength. The 331 repeated test rows still matter for uncertainty estimates.
- **Scientific question.** All 137,383 single-nucleotide records carry the reference base at index 255. The other records comprise 5,355 deletions, 2,003 insertions and 4 oligonucleotide polymorphisms. Correct v5 §2.1. The model distinguishes reference contexts of recorded somatic sites from sampled background. A score on these balanced windows cannot be interpreted as a patient's cancer risk.
- **Observed results.** The saved logs report HyenaDNA 0.9683, Caduceus-PS 0.9624, Mamba 0.9479, Basset-small 0.9446 and Basset-full 0.9427. One run per configuration leaves the 0.0059 lead over Caduceus uncertain. The model scores here come from existing artifacts. I did not retrain or independently rescore the networks.
- **Hybrid remains provisional.** `reports/hybrid_results.json` reports 0.9545 at a best-validation step of 33,000. Both local best checkpoints, including `best_val_step33000_auc0.9690.pt`, contain step 25,000. Recover the correct run and predictions before using this number. Mamba counts minibatches and Hybrid counts optimizer updates, so equal step labels do not establish equal training budgets.
- **Claims to revise.** In v5 §§3.4 and 4.2, only Mamba has a reported result under both protocols. Comparing its 0.980 with HyenaDNA evaluated under a different protocol cannot show a ranking reversal. Separate experiments are also needed to isolate attention, bidirectionality or reverse-complement effects.

## The next study

**Suggested title** — *How control-site selection affects DNA sequence benchmarks for somatic mutation sites in cancer*

1. **Define the comparison before training.** Retain the existing dataset as a diagnostic benchmark. Build a second evaluation in which both classes come from similarly sequenced regions with adequate coverage to detect a mutation. Balance coding status as well as chromosome and GC. If coverage is unavailable, a CDS-only analysis is a useful sensitivity check. Document that it cannot establish equal sequencing coverage.
2. **Measure the effect of sampling.** Compare the same models across control strategies with the split held fixed. Change the split separately if testing its effect. Include a central trinucleotide baseline and a simple sequence-composition baseline. Report annotation diagnostics separately. A related [TCGA hotspot study](https://pmc.ncbi.nlm.nih.gov/articles/PMC13741554/) already considers sequencing opportunity and tighter matching. The opportunity here is to quantify how these choices affect conclusions across architectures.
3. **Check stability and generalization.** Use several training seeds, comparable budgets measured in examples or optimizer updates, and saved per-site predictions. Report paired 95% intervals on AUROC differences with resampling by independent genomic blocks. Report BRCA and GBM separately. Because the current test informed these revisions, reserve a fresh cohort or untouched chromosomes for confirmation.
4. **Make the results reproducible.** Recover the code that created the balanced test. The saved notebook cell 5f omits the balancing step. Reconcile the Caduceus tokenizer in the log (12 tokens) with the current script (7). Update the tables from verified outputs and finish the references and figures.

A substantial decline under the corrected design could be an informative result. If scores remain high and the differences replicate, the architecture comparison becomes more persuasive.

## Scope and audit trail

The requested folder contains a separate patient-level brain-tumor manuscript. Its PDF gives approximately 161 combined test cases on page 20 and 1,247 held-out profiles on page 22. The accompanying `Mamba Brain Cancer Experiments/github_repo/src/dataset.py` generates placeholder CGGA DNA at lines 944–952. I could not verify the clinical or external-validation claims. Keep them separate from the 512-base benchmark.

The assessment uses the supervisor draft v5, project context, learning guide, and the linked `mamba-main` workspace. The [read-only audit script](audit_test_annotations.py) reproduces the table's annotation columns using the saved CSVs and local GTF. Run `python reports/audit_test_annotations.py` from the workspace root. It requires only the Python standard library and the local inputs.

Each test row mapped to one distinct coordinate using chromosome, label and sequence. The audit preserves multiplicities except in the unique-position analysis, and tests the anchor against the union of [GENCODE features](https://www.gencodegenes.org/pages/data_format.html) with 1-based inclusive coordinates. For a binary score, AUROC is the mean of sensitivity and specificity with half credit for ties. The full-test value is (7,700/7,902 + 7,608/7,901) / 2 = 0.968676. The test CSV's SHA-256 begins with `99E9E4D42FD7205E`.

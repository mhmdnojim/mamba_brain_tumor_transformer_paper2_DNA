# Diagnostics summary

| Diagnostic | Statistic | p-value | Severity |
|---|---|---|---|
| GC content | delta_mean = +0.0061 | 7.44e-54 | LOW |
| Chromosomal | chi2 = 823.9 | 3.07e-159 | HIGH |
| CpG dinucleotide | delta = +0.00468 | 0.00e+00 | HIGH (biological -- keep) |

## Interpretation

- **HIGH/CRITICAL severity = technical shortcut.** Model can hit high AUC without learning cancer biology. Must be fixed before claiming biological discrimination.
- **CpG enrichment is real biology** (C->T at methylated CpG is a known cancer mutational signature). Do not flatten it via matching; the model *should* see this.
- Recommended action: regenerate negatives with bedtools shuffle (or Ensembl-based equivalent) matching on chromosome + GC + region type simultaneously. Repeat status filtering only if the repeat-overlap delta is HIGH or above.
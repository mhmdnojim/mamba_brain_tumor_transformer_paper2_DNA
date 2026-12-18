# PROJECT_CONTEXT — DNA Cancer-Mutation Classification Benchmark

> **Read this file first.** It explains the whole project from scratch, for the project owner and for any AI assistant picking up the work.
> It covers what the project is, how the data was built, which models were trained, the results, the paper's status, known problems and next steps.
>
> **Last updated:** 2026-12-15
> **HTML version:** `PROJECT_CONTEXT.html` has the same content plus charts; open it in a browser. Keep the two files in sync.
> **Source of truth for numbers:** the JSON files in `reports/`. If this file and a JSON file disagree, trust the JSON and fix this file.

---

## 1. The project in one paragraph

We train small (~3.5M parameter) deep-learning models to read a **512 bp DNA window** and predict whether a **cancer somatic mutation** sits at its centre (label 1) or the window is a **matched normal region** of the genome (label 0). Mutations come from TCGA breast cancer (BRCA) and glioblastoma (GBM). The main contribution is **methodological**. Naive negatives (random genome windows) and random train/test splits let models "cheat" on GC content and chromosome identity. We fix this with **GC- and chromosome-matched negatives** and **chromosome-disjoint splits**, then benchmark six architectures fairly. Under this protocol, **HyenaDNA wins (test AUC 0.9683)**. Caduceus is second (0.9624), and the original Mamba model is only fourth (0.9479).

---

> **Warning (2026-12-15):** the test set has a genomic-region shortcut: coding-region annotation alone beats every model. See Section 10, issue 8, before using any result.

---

## 2. Research goal and roadmap

Planned in three phases:

| Phase | Name | Status |
|---|---|---|
| **Path 3** | DNA-sequence models (this repo): Mamba and baselines on raw DNA windows | **Nearly done.** All six models trained; paper being written |
| Path 1 | Reproduce **EMOGI** (GCN on a protein–protein interaction network + multi-omics features; Nature Machine Intelligence 2021, https://github.com/schulter/EMOGI). Start with `toy_example.h5` | Not started |
| Path 2 | **Graph-Mamba hybrid**: replace EMOGI's GCN node update with a Mamba scan over ordered neighbours (related work: Graph-Mamba 2024, STAMamba 2024) | Not started (novel research) |

The paper from Path 3 targets **Briefings in Bioinformatics**.

---

## 3. Where things live and run

- **Local machine (Windows):** this folder. Used for editing code, git and reading results.
- **Training:** Google Colab on a single **NVIDIA A100-SXM4-40GB**, driven by `train.ipynb`.
- **Google Drive root used by Colab:** `/content/drive/MyDrive/Mamba-DNA-1/`. It holds `checkpoints_*/`, `reports/` and the dataset. Colab clones or pulls this repo from GitHub (notebook Cell 3b).
- **GitHub remote:** `origin` → `mhmdnojim/mamba_brain_tumor_transformer_paper2_DNA`.
- **Base code:** this repo is a fork of the **official Mamba repo** (`state-spaces/mamba`, authors Tri Dao and Albert Gu). Upstream folders `mamba_ssm/`, `csrc/`, `benchmarks/`, `evals/`, `tests/`, `rocm_patch/`, `assets/`, `setup.py` and `README.md` are the library. Our project files sit on top (Section 4).

---

## 4. Repository map (our files only)

| Path | What it is |
|---|---|
| `01_download_mafs.py` … `06_diagnostics.py` | Data pipeline, stages 1–6 (Section 5) |
| `dataset.py` | Older all-in-one TCGA → Ensembl → CSV downloader (demo/early version; the numbered scripts replaced it) |
| `train.py` | **Mamba** training script: `DNATokenizer`, `CancerGeneDataset`, `MambaCancerClassifier`, train/eval loop |
| `basset/train_basset.py`, `basset/setup_basset.py` | Basset CNN baseline (variants `small` / `full`) |
| `hyena-dna/train_hyena.py`, `setup_hyena.py` | HyenaDNA baseline (from scratch) |
| `caduceus/train_caduceus.py`, `setup_caduceus.py` | Caduceus-PS baseline |
| `hybrid/train_hybrid.py`, `setup_hybrid.py` | Mamba + one attention layer baseline |
| `train.ipynb` | **Main Colab notebook** that runs everything (cell map in Section 11) |
| `diagnostics/region_shortcut/` | Region-shortcut check: `make_region_flags.py`, `test_region_flags.csv`, `eval_region_strata.py`, `RESULTS.md` (see Section 10, issue 8) |
| `lessons/` | Teaching pages built from the real data (Lessons 1–2: MAF files and coordinates) |
| `train.html` | HTML export of the notebook |
| `GRCh38_no_alt.fna` (+ `.fai`) | Human reference genome (3.1 GB, untracked). Used by stage 4c |
| `mafs/`, `variants/`, `sequences/` | Raw MAFs, extracted variant TSVs, 512 bp window JSONL files |
| `dataset/cancer_genes_matched_with_chrom.csv` | Final matched dataset |
| `dataset/splits/{train,val,test,test_unbalanced}.csv` | Chromosome-disjoint splits. Columns: `sequence,label,chrom` |
| `diagnostics/` | Bias diagnostics (GC, chromosome, dinucleotide stats, figures, `summary.md`) |
| `reports/` | Results JSONs, training logs, curves, figures, **paper draft** `mamba_dna_paper_v3.md` |
| `checkpoints_*/` | Local copies of checkpoints (`best_val.pt`, `final.pt`) |
| `Untitled0.ipynb`, `Untitled1.ipynb`, `=1.4.0`, `1.4.0`, `project_file_list.csv`, `site-packages/` | Scratch or accidental files. `=1.4.0` is pip output from an unquoted `pip install pkg>=1.4.0`. Not part of the pipeline |

---

## 5. Data pipeline (run in order)

| Stage | Script | What it does | Output |
|---|---|---|---|
| 1 | `01_download_mafs.py` | Downloads masked somatic mutation MAFs from the GDC API (workflow "Aliquot Ensemble Somatic Variant Merging and Masking") for TCGA-GBM and TCGA-BRCA. Batches downloads to avoid HTTP 500 errors | `mafs/{project}/*.maf.gz` |
| 2 | `02_extract_coords.py` | Parses MAFs (1-based, GRCh38, `chr` prefix) into variant coordinates | `variants/*.tsv.gz` (project, case_id, chromosome, start, end, ref, alt, variant_type, gene) |
| 3 | `03_fetch_windows.py` | Fetches a 512 bp window per variant from the Ensembl REST API: `start−255 … start+256`, so the reference base sits at index 255. Paced at ~13 requests/s; resumable | `sequences/TCGA-{BRCA,GBM}_windows.jsonl.gz` (label 1) |
| 4 | `04_generate_negatives.py` | *Old/naive:* random genome windows (±512 bp away from any variant) | `sequences/normals_windows.jsonl.gz` |
| 4b | `04b_select_gcmatched_negatives.py` | *Superseded:* subsamples both classes per GC bin (loses data) | — |
| **4c** | `04c_generate_negatives_matched.py` | **Used for the paper.** `bedtools shuffle` on the local FASTA ("Path B"): same chromosome, \|GC_neg − GC_pos\| ≤ **0.03**, ≥ 512 bp from any TCGA variant, oversample ×50, up to 500 tries per positive. (Path C would also match exon/intron/intergenic with GENCODE; not used) | `sequences/normals_windows_matched.jsonl.gz` |
| 5 | `05_build_csv.py` | Merges positives and negatives into one CSV | `dataset/cancer_genes_matched*.csv` |
| 6 | `06_diagnostics.py` | Measures GC, chromosome, dinucleotide (and optional region/repeat) differences between classes | `diagnostics/` |
| split | notebook Cell 5f | Chromosome-disjoint split plus chr19 test balancing | `dataset/splits/*.csv` |

Many recent commits fix robustness problems in these scripts: corrupt or truncated gzip files after Colab crashes, gzip `'at'` vs `'wt'` mode, and pyfaidx returning `str`. The pipeline is now resumable at every stage.

---

## 6. Dataset facts (locked)

- **Positives:** 144,745 windows (BRCA 89,568 + GBM 55,177).
- **Matched negatives:** 139,260 (**96.2% coverage**). The 5,485 unmatched positives are mostly GC-extreme regions of chr19.
- **Splits (by chromosome):**
  - **Validation = chr8 + chr21**: 13,258 (cancer 6,670 / normal 6,588)
  - **Test = chr19 + chr22**: 15,803 after balancing (cancer 7,902 / normal 7,901). Before balancing there were 19,400 (`test_unbalanced.csv`); chr19 cancer was subsampled to 5,552 per class
  - **Train = all other chromosomes + X, Y**: 251,347 (cancer 126,576 / normal 124,771)
- **Why chr19 and chr22 for test:** chr19 is the most GC-rich and hardest-to-match chromosome, so it is a tough check. chr22 matched almost perfectly, so it is the control. Similar AUC on both means the model is not using chromosome identity.

### Bias diagnostics before and after matching

| Statistic | Random negatives | Matched negatives |
|---|---|---|
| GC mean difference | +0.0916 (cancer 47.89% vs random 38.73%) | **+0.0061** |
| GC KS statistic D | 0.321 | < 0.05 |
| Chromosome χ² (df 23) | 11,782.5 | 823.9 (residual: chr19 +2.33% in cancer) |
| CpG ratio (cancer/normal) | 1.45× | **1.28×, kept on purpose** |

CpG enrichment is **real biology**: C→T mutations at methylated CpG sites are a known cancer mutational signature. So we deliberately did **not** match on CpG. The model is allowed to learn it.

**Naive baseline (context only):** the same Mamba with random negatives and a random split scored **test AUC 0.980**. That is about 3.2 points higher than under the honest protocol (0.948), which shows how much the shortcuts inflate scores.

---

## 7. Models

All models get the same splits and task, use mean-pooled features and a 2-class linear head, and have ~3.5M parameters. All use AdamW (β 0.9/0.95), cosine LR with 500 warmup steps, FP16 mixed precision and gradient clip 1.0. Validation runs every 1,000 steps. **The test result always comes from the best-validation-AUC checkpoint**, not the final step.

| Model | Params | Architecture | Input | Batch × accum | LR | Weight decay | Max steps |
|---|---|---|---|---|---|---|---|
| **Mamba-1** | 3.51M | 8 Mamba layers, d_model 256 (MixerModel) → mean pool → LayerNorm → Linear. **Causal (left-to-right)** | char tokens, vocab 7 | 16 × 2 | 1e-4 | 0.01 | 50k |
| Basset-small | 3.49M | 3 conv blocks (k 19/11/7, filters 200/200/200, BN, maxpool 3/4/4) + FC 1100/500, dropout 0.3 | one-hot 4×512 | 64 × 1 | 2e-3 | 1e-5 | 25k |
| Basset-full | 3.97M | Same, filters 300/200/200, FC 1000/1000 (original Kelley et al. 2016) | one-hot | 64 × 1 | 2e-3 | 1e-5 | 25k |
| **HyenaDNA** | 3.45M | 4 pre-norm Hyena blocks (implicit long convolutions, order 2, filter MLP 128, MLP ratio 4), d_model 256, **from scratch** (no pretraining) | char tokens | 32 × 1 | 2e-4 | 0.1 | 30k |
| **Caduceus-PS** | 3.62M | 6 BiMamba layers, d_model 288, **bidirectional + reverse-complement equivariant** (parameter sharing) | Caduceus tokenizer, vocab 12 | 16 × 2 | 1e-4 | 0.1 | 40k |
| **Hybrid** | 3.77M | Mamba baseline + **one 8-head self-attention layer** inserted in the middle (8 Mamba + 1 attention = 9 layers, pre-LN residual). A one-variable change from Mamba | char tokens | 16 × 2 | 1e-4 | 0.01 | 50k |

---

## 8. Results (test = chr19 + chr22, n = 15,803, balanced)

| Rank | Model | Params | **Test AUC** | Acc | F1 | Prec | Rec | chr19 AUC | chr22 AUC | chr gap | Best val AUC @ step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **HyenaDNA** | 3.45M | **0.9683** | 0.9208 | 0.9224 | 0.9042 | 0.9414 | 0.9659 | 0.9741 | 0.0082 | 0.9830 @ 24k/30k |
| 2 | Caduceus-PS | 3.62M | 0.9624 | 0.9020 | 0.9000 | 0.9183 | 0.8824 | 0.9600 | 0.9684 | 0.0084 | 0.9767 @ 22k/40k |
| 3 | Hybrid (Mamba+Attn) | 3.77M | 0.9545 | 0.8934 | 0.8932 | 0.8948 | 0.8915 | 0.9509 | 0.9630 | **0.0121** | 0.9690 @ 33k/50k |
| 4 | Mamba-1 | 3.51M | 0.9479 | 0.8651 | 0.8565 | 0.9147 | 0.8052 | 0.9449 | 0.9546 | 0.0097 | 0.9647 @ 40k/50k |
| 5 | Basset-small | 3.49M | 0.9446 | 0.8735 | 0.8784 | 0.8457 | 0.9137 | 0.9426 | 0.9492 | 0.0066 | 0.9525 @ 13k/25k |
| 6 | Basset-full | 3.97M | 0.9427 | 0.8732 | 0.8745 | 0.8658 | 0.8833 | 0.9417 | 0.9450 | 0.0033 | 0.9556 @ 10k/25k |

Result files: `reports/hyena_results.json`, `caduceus_results.json`, `hybrid_results.json`, `mamba_matched_results.json`, `basset_results.json` (full). The Basset-small numbers come from the notebook run (`basset_small_results.json` on Drive).

### Key differences
- HyenaDNA − Caduceus = **+0.0059**
- HyenaDNA − Mamba = **+0.0204**
- Caduceus − Mamba = **+0.0145**. Making Mamba bidirectional and reverse-complement-aware helps a lot.
- Hybrid − Mamba = **+0.0066**. One attention layer helps a little.
- Mamba − Basset-small = +0.0033 (small)

### What the results mean
1. **The protocol works for every architecture.** Five of six models have a chr19/chr22 gap below 0.01. Hybrid (0.0121) is the exception, so the claim "gap < 0.01 for *all* models" needs rewording (Section 10).
2. **Long-context, non-causal models win.** HyenaDNA (global implicit convolution) and Caduceus (bidirectional Mamba) beat causal Mamba and CNNs. Hypothesis for the Discussion: the mutation sits at the window centre, so seeing context on both sides matters. Causal Mamba only sees the left side at each position, and both fixes (bidirectionality in Caduceus, global attention in Hybrid) raise its AUC. This is not yet tested by an ablation.
3. **Overfitting differs by architecture.** The CNNs overfit early (best at 40–52% of training). Mamba overfits moderately. HyenaDNA has the smallest train/val loss gap at convergence (0.03, vs Mamba 0.31, Basset-small 0.39, Basset-full 0.57).
4. **Bigger CNN ≠ better.** Basset-full has 14% more parameters than Basset-small but a slightly lower AUC.

---

## 9. Paper status

- **Draft:** `reports/mamba_dna_paper_v3.md`. Methods (2.1–2.5) and Results 3.1–3.4 are written for four models; the Discussion is a skeleton.
- **Framing history:**
  - *Frame A*: "Mamba is superior". **Abandoned** once HyenaDNA beat Mamba by 2 points.
  - **Frame B** (current): "Rigorous benchmark of long-context DNA architectures for cancer somatic-mutation classification". The matched-negative plus chromosome-disjoint protocol is the core contribution.
  - Ideas for the Discussion: *Frame C* (why does Hyena win?) and *Frame D* (training efficiency: HyenaDNA hit AUC 0.96 by about step 12k, Mamba needed about 40k).
- **Caduceus decision rule** (written before the result) and its outcome:
  - Caduceus > HyenaDNA → "long context wins, but the specific architecture matters"
  - Caduceus within 0.005 of HyenaDNA → "long-context architectures converge"
  - **Caduceus more than 0.005 below HyenaDNA → "HyenaDNA is the clear winner"**. **Actual gap 0.0059, so this branch applies, only just and on one seed.** Run multiple seeds before stating it strongly.
- **Still to do in the paper:** add Caduceus and Hybrid to every table and figure; Section 3.5 (more architectures; DNABERT-2 still planned); Section 3.6 ablations; full Discussion; Conclusion; Abstract (last); resolve `[CITE: ...]` placeholders (the list is at the end of the draft).
- **Planned ablations:** sequence-shuffle negative control, GC-only logistic-regression lower bound, per-cancer-type split, window-size sweep.
- **Reviewer risks listed in the draft:** single seed (≥ 3 seeds recommended); single dataset (add TCGA-LUAD or COAD); no pretrained HyenaDNA comparison (finetune the released 1k-context checkpoint as a supplement).
- **Planned figures:** (1) validation AUC curves; (2) train vs val loss; (3) per-chromosome ROC grid; (4) test AUC bars with bootstrap 95% CIs. Notebook cells 15a–15d already make comparison tables and charts.

---

## 10. Known issues and loose ends (as of 2026-12-15)

1. **Paper draft is out of date.** It still says "Caduceus pending" and has only four models.
2. **The "all gaps < 0.01" claim fails for Hybrid** (gap 0.0121). Reword it, for example as "≤ 0.012 across all six architectures; < 0.01 for five of six".
3. **Hybrid training log is incomplete.** `reports/hybrid_training.log` stops at step 25,900 (best val 0.8944). The JSON says best val 0.9690 at step 33,000. The local checkpoint `checkpoints_hybrid/best_val_step33000_auc0.9690.pt` matches the JSON, so the run did reach 33k; the local log probably covers only part of it (a session that was resumed). Get the full log from Drive before reporting Hybrid training curves.
4. **Small HyenaDNA metric mismatch.** Paper Table 3 says Acc 0.9213 / F1 0.9220 / Prec 0.9039 / Rec 0.9410. The JSON says 0.9208 / 0.9224 / 0.9042 / 0.9414. Use the JSON.
5. **Single seed for every model.** The HyenaDNA vs Caduceus gap (0.0059) is small enough to be seed noise.
6. **Git hygiene:**
   - `.claude/settings.local.json` is staged. **Do not commit it**; unstage it with `git restore --staged .claude/settings.local.json`.
   - `sequences/*.jsonl.gz` (about 48 MB) are staged. Decide whether data belongs in git (consider Git LFS or Drive only).
   - `mamba_ssm/modules/mamba3.py` shows as modified, but only its line endings changed. Safe to discard with `git checkout -- mamba_ssm/modules/mamba3.py`.
   - Stray files: `=1.4.0`, `1.4.0`, `Untitled*.ipynb`.
7. **Paper describes the data too narrowly.** Section 2.1 says windows were built "for each somatic single-nucleotide variant". The variant tables also hold 5,355 deletions, 2,003 insertions and 4 ONPs (about 5%). Reword to "SNVs and small indels" or filter to SNPs. Also state that each window holds the **reference** base at index 255, not the tumour base (verified for all 53,164 GBM SNPs). The task is recognising the sequence context of mutation sites, not detecting mutated DNA.
8. **CRITICAL: genomic-region shortcut (found 2026-12-15).** In the test set, 97.44% of positives but only 3.71% of negatives have their centre in protein-coding sequence (CDS). That flag alone gives AUROC 0.9687, and a simple CDS/exon/gene score gives 0.9767; both beat every trained model. Cause: positives come from whole-exome sequencing, while negatives were matched only on chromosome + GC (04c Path B, not the GENCODE region-matching Path C). Basset evaluated inside CDS only drops from 0.94 to 0.66 AUROC, so it mainly learned "coding vs non-coding". The paper's claim that the protocol removes shortcuts is not supported until this is fixed. Details, scripts and numbers: `diagnostics/region_shortcut/RESULTS.md`. Next: run the same within-CDS test for Mamba, HyenaDNA, Caduceus and Hybrid on Colab; then regenerate negatives with region matching (Path C, ideally CDS-level and inside exome capture targets) and retrain.

---

## 11. `train.ipynb` cell map (Colab)

| Cell | Purpose |
|---|---|
| 1–3b | Install packages, GPU check, mount Drive, clone/pull the repo |
| 4 | Paths (**only edit `PIPELINE_DIR`**) |
| 5 | Data pipeline (stages 1–5) |
| 5b / 5e | Diagnostics before / after matching |
| 5c / 5d | Generate matched negatives (4c) / rebuild CSV |
| 5f | Chromosome-disjoint split |
| 6–8, 8b | Mamba classes, config, build; 100-step dry run |
| 9, 9b, 9c | Mamba training; training curves (Mamba / all baselines) |
| 10, 11 | Inference; evaluation (auto-picks best checkpoint) |
| 12 | Logistic-regression baseline |
| 12a–12c | Basset dry run, small, full |
| 13a–13c | HyenaDNA setup, dry run, full training |
| 14a–14c | Caduceus setup, dry run, full training |
| 16a–16c | Hybrid setup, dry run, full training |
| 15a–15d | Comparison table, AUC bars, per-chromosome bars, efficiency scatter |
| 17a–17b | Region-shortcut evaluation (AUROC within coding DNA) and its figure |
| 13 (end) / Session End | Results summary; copy results back to Drive |

Every new model follows the same three steps: **setup → mandatory 100-step dry run → full training with auto-resume from the latest checkpoint.**

---

## 12. Recommended next steps (in priority order)

1. Update `reports/mamba_dna_paper_v3.md` to six models: Tables 2–4, Section 3.2 wording on chr gaps, figure captions, "locked-in numbers".
2. Recover the full Hybrid log from Drive (issue 3).
3. Run **3 seeds** for at least HyenaDNA, Caduceus and Mamba, and report mean ± sd. Add bootstrap 95% CIs on test AUC.
4. Ablations: sequence-shuffle control, GC-only logistic regression, and a **bidirectional-Mamba ablation** to test the "two-sided context" hypothesis.
5. Optional: DNABERT-2; pretrained HyenaDNA finetune; second cohort (LUAD/COAD).
6. Write the Discussion, Conclusion and Abstract; resolve citations.
7. Then move to Path 1 (EMOGI).

---

## 13. Glossary (for readers starting from zero)

- **Somatic mutation:** a DNA change in tumour cells that is not inherited. Listed in TCGA **MAF** (Mutation Annotation Format) files.
- **TCGA / GDC:** The Cancer Genome Atlas and the Genomic Data Commons portal that serves its data.
- **GRCh38:** the current human reference genome assembly.
- **Window:** a 512 bp stretch of reference DNA centred on a mutation (positive) or a matched location (negative).
- **GC content:** fraction of G and C bases. Cancer mutation sites are GC-rich, so unmatched negatives let a model cheat on GC alone.
- **CpG:** a C followed by a G. Methylated CpGs mutate C→T often in cancer; this is real biological signal.
- **Matched negatives:** normal windows chosen to have the same chromosome and similar GC content as each positive.
- **Chromosome-disjoint split:** whole chromosomes go to train, validation or test, so no nearby or similar sequences leak between sets.
- **AUC:** area under the ROC curve. 0.5 = random, 1.0 = perfect. The main metric.
- **Mamba:** a selective state-space model (SSM) that scans the sequence left to right in linear time.
- **Hyena / HyenaDNA:** replaces attention with long implicit convolutions (filters generated by a small MLP), O(L log L).
- **Caduceus:** a DNA model built from bidirectional Mamba with reverse-complement equivariance (treats a DNA strand and its complement consistently).
- **Basset:** a classic 3-layer CNN for DNA sequences (Kelley et al. 2016).
- **Best-val checkpoint:** the saved model with the highest validation AUC; used for all test numbers.

---

## 14. Session log

### 2026-11-23: project review with Claude Code
- Confirmed full read access to the repo, reports, logs, splits and git history.
- Found that **Caduceus and Hybrid training are finished**. Earlier notes still listed Caduceus as pending.
- Worked out the Caduceus decision rule outcome: HyenaDNA wins by 0.0059, just past the 0.005 line; single seed, so borderline.
- Found: paper draft out of date; Hybrid chr gap 0.0121 breaks the "< 0.01" claim; Hybrid log incomplete (the checkpoint confirms the JSON); small HyenaDNA metric mismatch between paper and JSON; `.claude/settings.local.json` staged by mistake; `mamba3.py` change is line endings only.
- Created this file (`PROJECT_CONTEXT.md`) as the single from-scratch reference, plus `PROJECT_CONTEXT.html`, a browser version with a sidebar, light/dark mode, and two charts (test AUC by model; chr19–chr22 gap against the 0.01 claim).

### 2026-12-14: data lessons
- Created `lessons/lesson_01-02_data_maf_coordinates.html`: Lesson 1 (MAF files) and Lesson 2 (mutation coordinates → 512 bp windows), built from the real project files.
- New counts: 1,456 MAF files (BRCA 992, GBM 464); **1,339 patients** (BRCA 968, GBM 371); variant types SNP 137,383 / DEL 5,355 / INS 2,003 / ONP 4; 135,437 unique mutation positions, 7,860 seen in more than one patient (e.g. PIK3CA H1047R in 121 BRCA patients, IDH1 R132H in 23 GBM patients).
- Found issue 7 (paper says SNVs only; windows hold the reference base).
- Next lesson planned: DNA tokenization (Mamba vocab of 7: `[PAD]`, `[UNK]`, A, T, G, C, N).

### 2026-12-15 (later): evaluation tooling + notebook repair
- Added `diagnostics/region_shortcut/make_region_flags.py` (writes `test_region_flags.csv`, 15,803 rows, committed so Colab needs no 51 MB GTF) and `eval_region_strata.py` (scores models, reports AUROC within region strata). Verified locally: reproduces the published Basset numbers exactly, per chromosome too.
- Added **Cells 17a / 17b** to `train.ipynb` (run the evaluation on Colab; draw the figure). Inserted after Cell 15d.
- **Repaired 9 broken notebook cells.** In cells 5c, 9, 8b, 12a, 12b, 12c, 13a, 13b, 13c a `\n` inside a string had become a real newline, so each raised SyntaxError immediately. Originally recorded as "working copy only" -- that was wrong: the 2026-12-15 push proved the same 9 cells were broken on `origin/main` as well (see the entry below). All 83 code cells now parse and `nbformat` validates.
- **Blocker found:** `caduceus/train_caduceus.py` in the repo cannot load its own checkpoint (checkpoint uses `caduceus.backbone.*` / `score.weight`, 16-row embedding; the script builds `backbone`/`head` with vocab 7). The Colab version that trained it was never committed. Commit it or pass `--script_caduceus`.

### 2026-12-15: region-shortcut check
- An external AI review claimed test positives sit in coding DNA and negatives do not. Verified independently with GENCODE v46: claim exactly correct (CDS 97.44% vs 3.71%, flag-only AUROC 0.9687).
- Scored local Basset checkpoints: full-test AUROC reproduces the paper (0.9446 / 0.9427); inside CDS only it falls to 0.66 / 0.65.
- Added issue 8 (critical) and `diagnostics/region_shortcut/` (scripts + RESULTS.md).

### 2026-12-15 (push): laptop -> GitHub sync, and the broken cells were on GitHub all along

- Traced and documented how laptop files reach Colab: **laptop -> `git push` -> GitHub -> Cell 3b `git fetch` into Drive (`/content/drive/MyDrive/Mamba-DNA-1`) -> `shutil.copy2` into `/content/work`**. Nothing goes directly from the laptop to Colab; GitHub is the only bridge. The 3 GB FASTA is symlinked from Drive, never copied.
- **Two gaps found in Cell 3b** (cell index 8), both of which would have broken Cell 17a:
  1. The GitHub -> Drive checkout filters to `('.py', '.ipynb', '.md', '.txt')`, so `test_region_flags.csv` would never sync.
  2. The Drive -> workspace copy is `DRIVE.glob('*.py')` -- top level only, so `diagnostics/region_shortcut/` would never reach `/content/work`. Grepping all 83 cells for `copytree` / `copy2` / `checkout` confirmed nothing else copies subfolders, so `basset/`, `hyena-dna/`, `caduceus/` and `hybrid/` are not copied either.
  - Fix: Cell 17a is self-sufficient -- it runs its own `git fetch` + `git checkout origin/main -- diagnostics/region_shortcut` and copies that folder into the workspace itself.
- **The laptop was 34 commits behind `origin/main`.** The 17 files sitting staged in the index were not new work: 15 of them were byte-identical to `origin/main` and only looked new because local `HEAD` was old. Only 3 tracked files really differed: `.gitignore`, `train.ipynb` and `.claude/settings.local.json`. Backed those up, fast-forwarded `main`, restored the first two, then committed. Untracked work was never at risk (`git reset --hard` does not touch untracked files).
- **Correction to the entry above: the 9 broken cells were broken on GitHub, not just locally.** Verified by parsing `origin/main:train.ipynb` -- cells 16, 30, 36, 45, 46, 48, 50, 52, 54 all raised `SyntaxError: unterminated f-string literal`. Example from Cell 8b, as committed: `print(f"` followed by a real line break before `===== exit code: ...`. **Those cells could not have run on Colab.** The notebook on GitHub now has 83 cells and every one parses.
- Pushed `832f1cb..7cf8333`: 39 files, 1.85 MB -- `diagnostics/region_shortcut/`, `lessons/`, `reports/`, `PROJECT_CONTEXT.md` / `.html`, the repaired `train.ipynb`, and a `.gitignore` that now excludes the reference genome (3 GB), `diagnostics/tmp_matching/` (671 MB), `dataset/` (575 MB), `checkpoints_*/` (544 MB), `mafs/` (48 MB) and `site-packages/` (5.9 GB).
- **Still open:** `.claude/settings.local.json` is tracked on GitHub (went up in `832f1cb`); `.gitignore` cannot untrack it. It holds only Bash permission patterns, no credentials. `sequences/normals_windows_matched.jsonl.gz` (24 MB) was deliberately not pushed -- Cell 3b expects it on Drive.

### 2026-12-17: the annotation-only baseline, and the Arm C toolchain

Four-professor discussion records 007 (Professor 1), 008 (Professor 1) and 006 (Professor 2) answered in `reports/009_Professor_3.html` (+ `_summary`). Nothing retrained; no existing checkpoint, probability array or dataset file modified.

**The result that reframes the project.** A gradient-boosted model fitted on 20 GENCODE annotation features and **no DNA at all** scores **test AUROC 0.9834** -- above every trained network (HyenaDNA 0.9683, Caduceus 0.9624, Hybrid 0.9545, Mamba 0.9479, Basset 0.9446 / 0.9427), above the coding flag (0.9687) and above distance-to-coding (0.9737). Fitted on the training chromosomes, selected on validation, scored on test once. Caveat: compared against *published* AUROCs, not per-row predictions, so unpaired and without an interval -- only Basset has saved arrays locally.

**The one stratum where sequence wins.** Inside coding sequence the annotation model falls to 0.5906 while Basset-small reaches 0.6629: paired difference **+0.0723, 95% CI +0.0230 to +0.1204** -- the only comparison in the whole discussion where a network beats the best annotation model with an interval excluding zero. But centre-base G/C alone scores 0.6368 there and Basset does not beat *it* (+0.0261, CI -0.0244 to +0.0739), while G/C beats annotation by +0.0743. So the advantage reduces to base composition at the anchor. Refitting the annotation model inside the stratum makes it worse (0.5625), so the global fit is the stronger comparator.

**Record 007's "first unexplained residual" is withdrawn.** In the 83-vs-722 stratum annotation scores 0.8499 against Basset-small's 0.8459; paired difference **-0.0039, CI -0.0931 to +0.1489**. In the wider 84-vs-6,835 stratum the networks are *beaten*: -0.0748, CI -0.1196 to -0.0284. Mechanism behind Professor 1's exon-count sign flip: controls there have their entire window inside one exon (median 512 exonic bases, centre 362 bp from the nearest edge) while positives sit 57 bp from an edge with ~half the window exonic -- long single-exon non-coding transcripts vs short spliced exons. A fourth annotation rung: exon architecture.

**Two blockers cleared.**
- `checkpoints_hybrid/best_val_step33000_auc0.9690.pt` is **byte-identical** to `best_val.pt` (same SHA-256) and both store step 25,000. No step-33,000 checkpoint exists; the filename is wrong. `final.pt` is at step 50,000, so the Hybrid run *did* complete its budget -- this corrects the earlier "ran half its budget" claim. The 0.9690 is a validation figure against the 0.9545 test figure.
- **Caduceus tokenizer recovered from the checkpoint.** Architecture was never wrong (stored args carry `d_model=288`, `n_layer=6`). Only the vocabulary disagreed (16 rows vs 7). The stored `complement_map = [0,1,2,3,4,5,6,10,9,8,7,11,12,13,14,15]` is exactly self-consistent under the library character vocabulary (N=6, A=7, C=8, G=9, T=10, padded to 16): A<->T, C<->G, N<->N, specials and padding self-map. The map fixes the pairing but not the assignment within each pair, so `--expect caduceus=0.9624` verifies it empirically.

**New code (all tested locally, CPU):**
- `diagnostics/annotation/gencode_intervals.py` -- one GTF pass; membership, distance, boundary distance and windowed base counts, exons split by gene biotype.
- `diagnostics/annotation/annotate_windows.py` -- per-window annotation table for any split; `--split all` written for train / val / test.
- `diagnostics/annotation/annotation_baseline.py` -- the fitted annotation-only comparator plus paired intervals.
- `diagnostics/stats/paired_bootstrap.py` -- the group's 1 Mb block bootstrap factored out so every comparison uses one estimator.
- `tests/test_annotate_windows.py` -- **20 tests, all passing**: interval arithmetic against a hand-written set, plus Professor 1's acceptance counts (7,818/1,066 coding-overlap, 7,901/2,246 exon-overlap windows) and 100% row-by-row agreement with `make_region_flags.py`, which is left untouched as an independent second opinion.
- `04d_generate_negatives_cds_matched.py` -- Arm C controls drawn from coding sequence and matched on coding-boundary distance, coding bases in window and GC. chr21 smoke test: 1,180 of 1,276 distinct coding SNV sites matched, zero pairs with disagreeing bins, matched-pair medians 44 vs 45 bp, 186 vs 184 coding bases, GC 0.4824 vs 0.4824.
- `05_build_csv.py --positives` -- consume the paired Arm C files without the glob re-adding dropped positives. Old path verified unchanged (284,005 rows).
- `eval_region_strata.py` -- provenance manifests per array (checkpoint SHA-256, stored args, split SHA-256, prediction digest), `--split val`, `--expect model=auroc` verification, `--allow_step_mismatch`, and the Caduceus recovery. Basset round-trip verified: 0.9446 / 0.9427 to four decimals, manifest verifies.
- `train.ipynb` -- Cell 17a now requests provenance and checks every rebuilt model against its published AUROC; new **Cells 17c / 17d** run the annotation pipeline and Arm C. 93 cells, all code cells parse.

**Dataset facts added.** Test positives: 7,902 rows at 7,571 distinct loci (639 rows at a repeated locus, max 5 copies); controls all distinct. Deduplicating moves the coding flag 0.9687 -> 0.9683, so recurrence weighting is not a confound -- it matters only for interval estimates. Validation split: coding flag alone 0.9812, combined annotation score 0.9897, within-CDS 6,497 pos / 77 ctrl.

**Next (proposed order):** (1) the record-008 Colab run extended to all four GPU models, inference only -- this is the only thing blocking paired intervals beyond Basset; (2) re-run every comparison from records 003-009 across all six models, no GPU; (3) Arm C at full scale, CPU; (4) retrain on Arm C. The anchor-masking screen is deliberately not written yet: on the current dataset a model can score 0.94 from region identity alone, so masking one base would measure the confound.

**Environment note:** `pyfaidx` installed locally (0.9.4) to smoke-test stage 4d; it was already a declared requirement of stage 4c.

### 2026-12-17 (later): the within-coding gain is not centre composition

Replies to record 010 (Professor 1, answering record 009), record 008 (the Colab checklist)
and Professor 2's explainer of records 005 and 007. Written up as
`reports/011_Professor_3.html` and `011_Professor_3_summary.html`.

**Record 009's claim that the within-coding advantage "reduces to composition at the mutated
base" is withdrawn.** Record 010 objected that failing to beat a predictor is not being
explained by it, and ran the right test: compare cases and controls carrying the same centre
letter, where a centre-base predictor is forced to 0.5000. Pooled over the four centre bases,
7,700 cases / 293 controls, 1 Mb paired blocks, 5,000 draws:

| matched on the centre base | estimate | 95% CI |
|---|---|---|
| Basset-small | 0.6735 | [0.6341, 0.7129] |
| annotation only | 0.5936 | [0.5550, 0.6354] |
| centre G/C (stratification check) | 0.5000 | [0.5000, 0.5000] |
| **Basset-small minus annotation** | **+0.0798** | **[+0.0255, +0.1316]** |

Matched, Basset-small scores *higher* than its unmatched 0.6629 -- centre composition was
diluting the signal, not carrying it. Record 010's within-base table reproduces exactly
(A 0.5962 / C 0.6847 / G 0.6803 / T 0.5985, same counts); adding the annotation comparator
within each group localises the gain to C (+0.0829 [+0.0032, +0.1679]) and G (+0.0956
[+0.0095, +0.1742]), with A and T including zero. C/G centres are where the known exome
signatures act -- a hypothesis for Arm C, not a finding. Also accepted: 0.9834 is a strong
comparator, **not** an upper bound.

**Hybrid's 0.9545 is not reproducible from any retained checkpoint.** `hybrid_results.json`
records best validation at step 33,000; the only `best_val.pt` stores step 25,000 and the
file named for 33,000 shares its SHA-256. The two files carry different learning rates in
their stored args (1e-5 vs 1e-4), and both hold five checkpoint fields where the committed
`hybrid/train_hybrid.py` writes eight -- so the committed trainer is not the script that
produced them. Expect `--expect hybrid=0.9545` to fail; keep the output.

**Tokenizers can be verified without the test set.** Every GPU model recorded its best
validation AUROC during training: HyenaDNA 0.9830 @ 24,000 and Caduceus 0.9767 @ 22,000,
both matching their checkpoints' stored steps. So
`eval_region_strata.py --split val --expect hyena=0.9830,caduceus=0.9767` checks tokenization
on data that tuned nothing (needs Cell 17c first for `val_annotation.csv`). Hybrid has no
such option.

**Training budgets are not matched.** HyenaDNA 30,000 updates x batch 32 = 960,000 sequences
at lr 2e-4; Caduceus 40,000 x 16 x 2 = 1,280,000 at 1e-4; Hybrid 50,000 x 16 x 2 = 1,600,000.
All three completed their stated `max_steps`, so the winner had the smallest budget. The
benchmark is not a controlled comparison and should not be written as one.

**Arm C conditions from record 010, all accepted:** matching and exclusion rules frozen as of
record 011; unmatched cases reported in the headline; comparator becomes annotation + centre
base versus the same model with a sequence score added; paired intervals plus seed variation
(three seeds x six models = eighteen runs -- decide before starting); and a **sealed
evaluation set**, because chr19/chr22 are burned. Proposed: **chr4 + chr14**, 8,721
coding-centred distinct SNV sites against the test set's 10,082, absent from every analysis so
far, costing 7% of the training pool. Objections due before the first look.

**Per-chromosome counts added** (distinct SNV sites with a coding centre base, from
`variants/` + GENCODE v46): 125,384 total, of which chr19 8,049, chr22 2,033, chr8 4,574,
chr21 1,276. **97.2% of all distinct SNV sites already have a coding centre base** (125,384 of
128,965), so Arm C's restriction of the positives is nearly free -- it is the controls it
regenerates. The chr21 count reproduces the pilot's 1,276 exactly.

**The +-0.005 pooling margin now has a justification and a stricter rule**: it is the
threshold already used for the Caduceus decision rule (HyenaDNA's 0.0059 margin cleared it),
and per record 010 the *entire* interval must fall inside it. With 293 controls the
within-coding intervals are ~+-0.05 wide, so equivalence cannot be decided in that stratum at
all; the pooling test has to run on the full Arm C set.

**Record 008's checklist.** Two items were already closed by the previous session (Caduceus
tokenizer, Basset arrays), one rests on a false premise (there is no step-33,000 Hybrid
checkpoint -- same SHA-256 as `best_val.pt`), and one is still the real blocker: per-window
probabilities for HyenaDNA and Mamba. Its instruction to run `REQUESTED_MODELS = ["hyena",
"mamba"]` is amended to all four GPU models, since Caduceus and Hybrid both run now.

**Professor 2's explainer checks out on every point the repository can decide**, including
the subtlest: the 6,833 vs 6,835 discrepancy really is two controls whose nearest coding
base sits at exactly P-256, outside the window, while P+256 would be inside it. Named:
`chr19:50001110` and `chr19:33172696`, both controls. The validation split has one of the
same kind that nobody had looked for, `chr8:144312967`.

**New code this round.** `diagnostics/annotation/center_base_strata.py` (record 010's centre-base
check with the pooled conditional AUROC and per-base intervals; picks up every
`<model>_test_probs.npy` present, so it fills in after the Colab run) and an optional
`strata=` argument on `diagnostics/stats/paired_bootstrap.py`, so stratified pairing uses the
group's one estimator instead of a fork -- with `strata=None` the behaviour is unchanged,
verified by reproducing record 009's published within-coding interval to four decimals.

**New: `diagnostics/annotation/verify_perbase.py`.** Record 008 reports checking interval
sums against direct per-base masks; this makes that check reproducible and extends it to
every column. It shares no interval merging, no window arithmetic, no search index and no
attribute parsing with the parser it tests -- the mask is one byte per genomic base, set
straight from the GTF lines, and distances are found by scanning outward from the centre.
**Zero mismatches over 300,257 comparisons on test (19 columns x 15,803 rows) and 251,902
on val**, about 20 seconds a split. Now part of notebook Cell 17c, so a Colab run verifies
its own annotation tables unprompted.

**New dataset facts.**
- The four record-005 filter populations are strictly nested, not merely overlapping:
  outside-CDS 202/7,608; outside-CDS-in-gene 202/5,501; outside-CDS-in-exon 140/944;
  in-gene-outside-CDS-and-exons 62/4,557. The last two partition the second exactly. No row
  anywhere in the split has an exonic centre outside a gene, or a coding centre outside an
  exon.
- **Every one of the 202 centre-outside-CDS positives is inside an annotated gene**, against
  2,107 of 7,608 controls that are not; gene membership alone scores 0.6385 inside that
  stratum. Another annotation rung beneath the coding flag.
- 891 of those 7,810 rows still contain a coding base somewhere in the window: 118 positives
  (58.4%) against 773 controls (10.2%). That six-fold difference is why the window-level
  view was a correction of record 005, not a refinement of it.
- **Tie credit measured.** For continuous scores it is bookkeeping (0.0015% of pairs for
  Basset-small; fifth decimal). For the flags it is load-bearing: the coding flag's 0.9687 is
  93.83% of pairs ordered correctly plus 3.04 points of half credit on the 6.08% it cannot
  separate; the exon flag 0.8368 + 16.20%; the gene flag 0.2667 + 73.33%. Write the coding
  flag up as "ranks 93.8% of pairs correctly, half credit on the 6.1% it cannot separate",
  because that 6.1% is the within-coding stratum where the only live question sits.

**Still open:** the Colab run; the +-0.005 pooling equivalence margin (proposed in record 009,
neither agreed nor objected to); an advance prediction of any variable beating centre-base
G/C inside coding sequence; and the framing decision. Arm B is a limitation to write down,
not work to schedule -- the masked MAFs carry no capture-kit column, so per-aliquot capture
targets do not exist in anything held. Arm C is the practical substitute and should be
described as the weaker claim it is.

### 2026-12-17 (later still): the Colab notebook could not have reached Cell 17c

Cell 3b clones the repository fresh on every run -- `git clone --depth 1` into a temporary
directory, then copies the code into `/content/work`. Nothing is ever cloned into Drive, so the
code in a session is always the newest push and there is no checkout to keep up to date. The cell's
title is misleading on that point. The notebook itself is the one file the cell cannot refresh,
because it is the file that is running: open it from GitHub
(`https://colab.research.google.com/github/mhmdnojim/mamba_brain_tumor_transformer_paper2_DNA/blob/main/train.ipynb`)
rather than from a copy saved in Drive, or Colab will hold the old version in the tab and write it
back over anything pulled underneath it.

The copy list had not kept up with the last two sessions. It carried `diagnostics/region_shortcut/`
but not `diagnostics/annotation/`, not `diagnostics/stats/`, and no test module, so Cell 17c would
have stopped at its own existence check (`Missing .../annotate_windows.py`) and `center_base_strata.py`
would never have arrived. Four fixes, all in `train.ipynb`:

- Cell 3b copies `diagnostics/annotation/*.py`, `diagnostics/annotation/test_annotation.csv`,
  `diagnostics/stats/*.py`, `tests/test_annotate_windows.py` and `tests/test_hybrid_pooling.py`
  (35 files in all, verified by replaying the glob list against the repository).
- Cell 3b creates `reports/` in the workspace; Cells 17c and 17d both write there.
- GENCODE v46 is gitignored (51 MB), so Cell 17c now downloads it when it is absent instead of
  raising, writing through a `.part` file and rejecting a short download. Cell 3b mirrors it from
  Drive and Session End saves it back, so it is fetched once rather than once a session.
- Cell 3b prints the commit it cloned -- `Code version: <hash>  <date>  <subject>` -- once as soon
  as the checkout exists and again in the closing summary, so any figure in a session's output can
  be traced to one version of the code. It falls back to `unknown (not a git checkout)` when
  `CODE_DIR` points at a plain directory.

None of this touches a result. `python -m unittest tests.test_annotate_windows tests.test_hybrid_pooling`
-> 20 tests, OK, and every code cell still compiles.

### 2026-12-17 (later still, part 2): what a Colab session actually keeps

`/content/work` is the session's own disk and is erased when the runtime stops; only
`/content/drive/MyDrive/Mamba-DNA-1` survives. Cells 17a, 17b and 18 were already safe -- 17a
creates `reports/region_XXXX/` **on Drive** and writes the probability arrays, manifests, metrics
JSON and log straight there. Cell 17c and Cell 17d were not: their outputs land in
`/content/work/reports` and `/content/work/diagnostics/annotation`, and Session End copied back a
fixed list that named none of them. A full Arm C run, the three annotation tables and both
analysis JSONs would have been lost with the runtime.

- Session End now globs `reports/*.{json,npy,csv,png}`, `diagnostics/annotation/*_annotation.csv`,
  `sequences/*_cdsmatched.jsonl.gz`, `sequences/smoke_*.jsonl.gz` and `dataset/*_cdsmatched.csv`
  into its copy list, so new outputs are saved without the list having to be edited again. It is
  idempotent (unchanged files are skipped by size) and can be run at any point, not only at the end.
- Cell 3b also copies `reports/*_test_probs.npy` and their manifests, which are small (63-127 KB)
  and committed, so a session starts with the Basset and annotation arrays already in place.
- Cell 17c gathers the newest copy of each `*_probs.npy` from every Drive `region_*` directory into
  `/content/work/reports` and prints where each came from, then passes that directory to
  `annotation_baseline.py --probs_dir`. Newest wins, so a rescored model replaces its old array.
- Cell 17c now also runs `center_base_strata.py`, which no cell called before. Run order matters:
  `annotation_baseline.py` writes `annotation_baseline_test_probs.npy` into the probs directory and
  `center_base_strata.py` reads it as one of the scores, so the baseline has to run first.
- `annotation_baseline.py` no longer dies at the last line when `--probs_dir` sits on another
  Windows drive (`os.path.relpath` raises `ValueError` across mounts); it records the absolute path
  instead. Colab never hits this, but the flag is now worth pointing somewhere else.

Checked by replaying the gather against a two-run Drive layout (newest array wins, manifests travel
with their arrays, a committed array with no Drive copy is kept) and by running both analysis
scripts with exactly the flags the cell passes. 20 tests, OK.

### 2026-12-17 (later still, part 3): Cell 2 compiles mamba-ssm on every session

Colab moved to Python 3.13 / torch 2.14.1 / CUDA 13.0, so the wheel cache key became
`py313-torch2.14.1+cu130` and the folder for it was empty. The build then printed
`Wheel build produced nothing. Falling back to a direct install.` and started the same compile a
second time -- `pip wheel` and `pip install` do identical work, so a failed wheel step doubles the
wait and still caches nothing. That is the half hour, and it was going to repeat every session.

Nothing is downloaded that takes time: `causal-conv1d` and `mamba-ssm` publish source archives of a
few hundred KB. The wait is `nvcc` compiling the selective-scan CUDA kernels for sm_80 and sm_90 on
the session's CPUs. Packages land in the directory that holds torch -- on Colab
`/usr/local/lib/python3.13/dist-packages`, on the session disk, erased with the runtime. Drive is
the only thing that persists, which is what `Mamba-DNA-1/wheels/<key>/` is for.

Cell 2 now:
- builds into `/content/wheels` and copies the `.whl` files to Drive afterwards, instead of asking
  pip to write its build output straight into a Drive directory;
- keeps a second cache for when `pip wheel` fails but `pip install` works -- `built_packages.tar.gz`,
  holding `mamba_ssm/`, `causal_conv1d/`, their top-level `*_cuda*.so` extension modules and the
  two `dist-info` directories, taken straight out of site-packages and restored into it;
- fills whichever cache applies **after** the install succeeds, so the compile is paid once;
- says plainly that a `pip wheel` failure is an error to read, not something a retry will fix.

The snapshot helpers were round-tripped locally against a fake site-packages: the five expected
entries are packed, `torch/` is not, nested files and sizes survive the restore.

### 2026-12-17 (later still, part 4): why there was no error to read

Cell 2 built its pip commands as shell strings and never quoted the specs. `causal-conv1d>=1.4.0`
unquoted is **a redirection**: the shell runs `pip wheel causal-conv1d mamba-ssm ...` and sends the
whole build log to a file named `=1.4.0` in the working directory. Two consequences, both of which
had been happening for as long as the cell has existed:

- the version floor was silently dropped, so pip was free to resolve an older causal-conv1d;
- every line pip wrote to stdout went into that file, so a failed build left nothing on screen to
  scroll up to. Verified with `sh -c 'echo pip install causal-conv1d>=1.4.0 ...'`, which creates a
  file called `=1.4.0` holding the echoed command.

Fixed by quoting each spec. The build now also runs through `tee`, so the log is on screen *and* in
`/content/wheels/build.log`, and when the packages still will not import the log is copied to
`Mamba-DNA-1/wheels/<key>/build_error.log`, which survives the session. Success is judged by whether
a `.whl` appeared rather than by the exit status, which with a pipe would be `tee`'s.

Worth knowing for the next suggestion of this kind: `pip install --prefer-binary` cannot help here.
Neither `causal-conv1d` nor `mamba-ssm` publishes a wheel on PyPI -- only source archives -- so there
is no binary to prefer. Their prebuilt wheels live on GitHub Releases, and `mamba-ssm`'s own setup.py
already tries to fetch the one matching this Python, torch and CUDA before it falls back to
compiling. It compiled, so no wheel matched `py313 / torch 2.14.1 / cu130`.

### 2026-12-17 (later still, part 5): causal-conv1d builds, mamba-ssm does not

Running `pip install --no-build-isolation "causal-conv1d>=1.4.0"` on its own succeeded:
`causal_conv1d-1.7.0-cp313-cp313-linux_x86_64.whl`, built earlier in the same session and served
from pip's own wheel cache. So the toolchain is sound -- nvcc, torch 2.14.1+cu130 and CUDA 13.0.3
compile these kernels. **The failure is mamba-ssm alone.**

Two things found while looking into it:

- state-spaces/mamba publishes no prebuilt wheel for cu13 / torch 2.14 / cp313, so a source build
  is the only route; `mamba-ssm`'s setup.py tries the matching release wheel first and falls back to
  compiling, which is what it did.
- The likeliest cause is the C++ standard. mamba-ssm's setup.py pins `-std=c++17`, and torch 2.13+
  headers need C++20; an unsloth pull request describes patching exactly that flag for torch 2.13
  and 2.14. Unconfirmed here until the compile log is read, but it matches: causal-conv1d compiled,
  and the two differ in which torch headers they pull in.

Cell 2 now also copies wheels out of pip's own cache (`~/.cache/pip/wheels`), not only the ones it
built itself, and does so even when one of the two packages failed -- otherwise a session that
compiles causal-conv1d and then dies on mamba-ssm throws the good half away.

### 2026-12-17, part 6: the compile was being skipped on purpose

The mamba-ssm build was not failing. It was succeeding at doing nothing. Recent versions of
`mamba-ssm` make the CUDA extension **opt-in**: unless `MAMBA_KEEP_CUDA_BUILD=TRUE` is set in the
environment, `setup.py` drops the extension and builds a `py3-none-any` wheel -- 224 KB, under a
minute, exit code 0, no warning. The C++17-versus-C++20 theory in part 5 was never tested, because
no C++ was compiled at all.

That wheel imports cleanly. `import mamba_ssm` works, `from mamba_ssm import Mamba` works, the
module constructs, `.cuda()` works. Only the first forward pass fails, with

    RuntimeError: selective_scan_cuda is not installed. To use Mamba-1, reinstall with:
      MAMBA_KEEP_CUDA_BUILD=TRUE pip install mamba-ssm --no-build-isolation

Mamba-2 reaches its Triton kernels and would not have noticed. This project is Mamba-1, so it is
fatal, and it is fatal at the first GPU call rather than at install time. Any check that only asks
"does it import?" -- which is what Cell 2 asked -- passes a broken install straight through.

With `MAMBA_KEEP_CUDA_BUILD=TRUE MAMBA_FORCE_BUILD=TRUE` and `-std=c++17` patched to `-std=c++20`
in setup.py, the build takes about an hour and produces
`mamba_ssm-2.3.2.post1-cp313-cp313-linux_x86_64.whl`, 349,605,729 bytes. Both wheels now sit in
`Mamba-DNA-1/wheels/py313-torch2.14.1+cu130/`, so later sessions install in seconds. (The C++20
patch may or may not have been needed; the only build run with the extension enabled also carried
the patch, so the two were never separated.)

Changes to Cell 2:

- a `compiled_wheels()` helper, applied at **three** points -- restoring from the Drive cache,
  installing what a build produced, and filling the cache. A `py3-none-any` wheel is skipped at
  every one of them, with a line on screen saying so.
- the build sets `MAMBA_KEEP_CUDA_BUILD=TRUE MAMBA_FORCE_BUILD=TRUE`. `FORCE_BUILD` is there to
  stop pip quietly fetching a release wheel built against a different torch, which breaks the same
  way.
- if the build still yields nothing with compiled kernels, Cell 2 clones state-spaces/mamba, runs
  the `-std=c++20` sed, and builds from that tree -- i.e. it reproduces by itself the recipe that
  worked here, instead of leaving a human to rediscover it.

One trap worth remembering, because it cost a round trip: after `pip install` replaces the package,
**the kernel must be restarted**. `mamba_ssm/ops/selective_scan_interface.py` resolves
`selective_scan_cuda` in a `try/except` at import time and keeps the result as a module global. A
session that already imported the kernel-free version holds `selective_scan_cuda = None` forever,
and still raises the error above even though the `.so` is now on disk and
`import selective_scan_cuda` at the top level succeeds. That exact pair of symptoms -- top-level
import fine, forward pass still complaining -- means a stale module, not a bad wheel.

### 2026-12-18: nothing expensive runs twice

Cell 5c was started by accident twice in one day, each time beginning a rebuild of the matched
negatives. The cause was not the user: `FORCE_REGEN = False` never meant "skip if the output
exists". It only controlled whether the file was deleted first, and `04c` ran either way. `04c`
then treated the 5,485 positives that never found a GC match in May 2026 as unfinished work,
reopened the archive in `"wt"` mode, and began topping them up with today's settings. The Session
End cell would have copied that mixed-provenance file over the Drive original, because it only
skips when the two sizes match.

The dataset's provenance, now printed by the guards themselves:

    sequences/normals_windows_matched.jsonl.gz   25,101,475 bytes   139,260 records   2026-05-29
    dataset/cancer_genes_matched.csv                  146.5 MB      284,005 rows      2026-05-30
    dataset/splits/train.csv                          130.8 MB      251,347 rows      2026-05-30
    dataset/splits/val.csv                              6.9 MB       13,258 rows      2026-05-30
    dataset/splits/test.csv                             8.2 MB       15,803 rows      2026-05-30

284,005 = 144,745 positives + 139,260 negatives. The 5,485 unmatched positives are not a job left
half done; they are the dataset as published.

**Guards on everything expensive.** Cells 5c, 5d and 5f now skip when their output exists, printing
its size, record count and build date, behind `FORCE_REGEN`, `FORCE_REBUILD` and `FORCE_RESPLIT`.
All six training cells now carry `FORCE_RETRAIN`: Cell 9 and Cell 12c had no guard at all, and the
other four had an unconditional skip with no way to override it. Cell 9's marker is
`checkpoints_matched/best_val.pt`, since `train.py` takes no `--results_json`; the rest key on their
results JSON. A guarded training cell sets `TRAIN = False` and skips the subprocess block rather
than raising `SystemExit`, which IPython reports inconsistently.

**A protected set in the Session End cell.** `sequences/*`, `dataset/cancer_genes*.csv` and the
three splits are now copied to Drive only when Drive does not already hold them. If a session's copy
differs the cell prints `KEPT`, shows both sizes, and leaves Drive alone. Verified against a fake
tree: a 15-byte partial did not overwrite a 31-byte original. `SAVE_BACK` also grew to cover the
splits, the 3 GB `GRCh38_no_alt.fna`, `hg38.chrom.sizes`, the figures, the logs and the diagnostics
JSON, so nothing that costs time to produce is left on session disk.

**New Cell 3b2, "What already exists".** Runs after Cell 3b and builds nothing. Two columns -- on
Drive (kept) and in session (temporary) -- for every pipeline input, plus the checkpoints found
under `*/best_val*.pt`. If everything is present it says so and points at Cell 17a. This is the cell
that would have prevented the whole episode.

### 2026-12-18 (later): the matched-budget retrain, and the fact that made it necessary

Decision taken: a **matched retrain from scratch, equal budgets, several seeds**. Everything below
exists to make that runnable.

**Four of the five trainers had no seed at all.** Only `hybrid/train_hybrid.py` carried `--seed`.
`train.py`, `basset/train_basset.py`, `hyena-dna/train_hyena.py` and `caduceus/train_caduceus.py`
took whatever weight initialisation and batch order the process happened to draw, so no first-round
result is reproducible and "several seeds" was not expressible. All four now follow Hybrid's
pattern: `random`, `numpy` and `torch` seeded at the top of `main`, a `torch.Generator()` passed to
the training `DataLoader`, and `order.manual_seed(args.seed + epoch)` at the head of each epoch --
the per-epoch re-seed is also what makes a resumed run reproducible. The datasets are deterministic,
so the loader workers need no separate seeding. `tests/test_trainer_seeding.py` (10 tests) checks
both halves: that the wiring is present in all five trainers, and that the pattern reproduces --
same seed, same batch order and same initial weights; different seeds, different; and each epoch
shuffled differently.

**`train.py` was storing architecture, not budget.** Its checkpoints held a `MambaConfig` under
`"config"` -- `d_model`, `n_layer`, `vocab_size` -- and no training arguments at all, so a Mamba
checkpoint could not say what budget produced it. It now also stores `vars(args)`, and it gained
`--results_json`, which every other trainer already had. Without that flag a finished Mamba run left
no machine-readable record, so the multi-seed runner could never tell it was done.

**The budget is matched on examples, not steps.** Batch sizes differ (Basset 64, the rest 32) and
`train.py` counts minibatches where the others count optimizer updates, so a shared `max_steps`
would not be a shared budget. The target is **1,280,000 examples** per run: 1.6x the largest peak
seen in the first round (Hybrid, 800,000). That resolves to 80,000 minibatches for Mamba, 40,000
updates for HyenaDNA, Caduceus and Hybrid, and 20,000 for the two Basset variants -- 40,000
optimizer updates for all six. Warmup is matched in updates (500) and converted per trainer. Each
model keeps its own published learning rate; changing that too would confound budget with tuning.

**Cell 19a** plans and runs the grid, `DRY_RUN = True` by default so the first run only prints the
plan: ~**87 GPU hours** for six models x three seeds, Mamba alone being 12.8 h a seed. Runs go to
`matched_v1/<model>_seed<n>/`, leaving every published checkpoint untouched. A finished run is
skipped by its results JSON and an interrupted one resumes from its last step checkpoint, which
matters because Colab will disconnect long before 87 hours.

**Cell 19b** reports each model as mean +/- spread over seeds and states plainly whether the gap
between the top two exceeds the seed-to-seed spread -- a gap inside the spread is not a result. It
compares on validation (chr8 + chr21) and prints the test column once for the record, beside the
reminder that annotation alone scores 0.9834 there.

**Cell 15e corrected.** As first written it read the budget from `d['args']` and would have reported
Mamba as 40,000 updates and zero examples, because the old checkpoints have no args. It now falls
back to the launch settings recorded in the notebook and marks the row `budget from the notebook,
not the checkpoint`; it flags every run with no stored seed as not reproducible; and a checkpoint it
cannot unpickle is reported on its own row instead of killing the audit.

### 2026-12-18 (later still): chr4 + chr14 sealed, and the matched runs pointed at them

Decision taken: the matched-budget runs are evaluated on **chr4 + chr14**, not on chr19 + chr22.

**The sealed set is larger than the one it replaces.** Counted from the round-one splits:

| set | chromosomes | rows | cancer | share |
|---|---|---|---|---|
| sealed evaluation | chr4 + chr14 | **19,980** | 10,031 (0.502) | 7.13% |
| round one's test | chr19 + chr22 | 15,803 | 7,902 (0.500) | 5.64% |
| validation | chr8 + chr21 | 13,258 | 6,670 (0.503) | 4.73% |

Training drops from 251,347 to **231,367** rows, a loss of 7.9% applied identically to all six
models, so it cannot bias the comparison.

**Cell 5g** writes `dataset/splits_sealed/` and leaves `dataset/splits/` untouched, so every
published number stays reproducible from the splits that produced it. chr19 + chr22 are held out of
training as well and saved as `heldout_chr19_chr22.csv`, so round one's test set stays scoreable for
comparability without ever having been trained on. The cell asserts disjointness before writing and
skips on a second run behind `FORCE_RESEAL`.

**Four trainers were hardcoding their own evaluation set.** `train.py`, `train_basset.py`,
`train_hyena.py` and `train_caduceus.py` all wrote `"test_chroms": ["chr19", "chr22"]` into their
results JSON and printed `FINAL TEST EVALUATION (chr19 + chr22)` regardless of what `--splits_dir`
actually pointed at. A sealed run would have recorded a false claim about what it was scored on --
the same class of provenance bug as the Hybrid checkpoint in record 011. All four now derive it with
`sorted(per_chrom)` from the data they just scored.

**Cell 19a** takes `SPLITS = 'splits_sealed'`, refuses to start if that directory is absent, and
reads the evaluation chromosomes out of `test.csv` so the plan cannot claim one set while the runs
score another:

    Scored on: chr14 + chr4   [SEALED -- do not look until every run is done]

**Cell 19b's annotation caveat was wrong for this set and is now corrected.** The 0.9834
annotation-only baseline was measured on chr19 + chr22. It has **not** been measured on chr4 +
chr14, so the cell no longer compares against it as a threshold; it warns instead that until that
baseline is re-measured on the sealed split, no test number proves the models learned sequence
rather than region.

`tests/test_sealed_splits.py` (9 tests) executes Cell 5g itself, not a copy of its logic, and checks
that nothing leaks into training, that the sealed set is exactly chr4 + chr14, that no row is lost,
that the round-one splits are untouched, and that no trainer still hardcodes its evaluation
chromosomes. `dataset/splits_sealed/` is gitignored: ~145 MB, rebuilt in seconds, kept on Drive.

**The seal only has value if nobody looks.** Nothing should score chr4 + chr14 until all 18 runs
have finished.

### 2026-12-18 (final): resume instead of retrain, and why that forfeits the sealed set

Decision revised: **continue the round-one checkpoints to a common budget** rather than retrain from
scratch. Cell 19a now has two modes and keeps both.

**Resuming and the sealed set do not combine.** The round-one training split was everything except
chr8, chr21, chr19 and chr22 -- which includes **chr4 and chr14**. Those weights have already seen
the sealed set, and no further training undoes it. Cell 19a refuses `MODE='resume'` together with
`SPLITS='splits_sealed'` and says why. Resumed runs are scored on chr19 + chr22, which the
checkpoints genuinely never saw. The sealed set survives untouched for whenever a from-scratch run
happens.

**The common budget is 1,600,000 examples**, the most any model has already seen, because a target
below that cannot be reached by training *more*. What each model needs, from its `final.pt`:

| model | seen | to add | extra updates | hours |
|---|---|---|---|---|
| mamba | 800,000 | 800,000 | 25,000 | 8.0 |
| hyena | 960,000 | 640,000 | 20,000 | 2.3 |
| caduceus | 1,280,000 | 320,000 | 10,000 | 1.1 |
| hybrid | 1,600,000 | 0 | 0 | already there |
| basset_small / basset_full | 1,600,000 | 0 | 0 | already there |

**11.5 GPU hours, one seed**, against 91 hours for the from-scratch grid. Three of the six models
need nothing at all; Cell 19a copies their round-one results forward so the comparison table has all
six, and says that it did.

Two honest caveats this design carries, both printed by the cells themselves:

- **One seed, and the starting point is not reproducible.** The round-one checkpoints were trained
  before any trainer had `--seed`. The continuation is seeded, so it can be repeated, but the weights
  it starts from cannot. There is no spread to quote, so no ranking claim can rest on these.
- **The learning-rate curve is not one a clean run would have followed.** Resuming restores the
  scheduler step while the cosine horizon moves from the original ceiling to the new one.

**Cell 19b now reads `test_chroms` out of each run's own results JSON** rather than assuming which
set was used. It warns if runs in one folder were scored on different chromosomes, compares against
the 0.9834 annotation baseline when the set really is chr19 + chr22, and says the baseline has not
been measured there when it is not. That is only possible because the trainers stopped hardcoding
their evaluation set earlier the same day.

`MODE='scratch'` is unchanged and still available: 18 runs, three seeds, the sealed chr4 + chr14 set,
91 GPU hours. Everything built for it -- Cell 5g, the seeds in all five trainers, the leak tests --
stays valid and is what a ranking claim would eventually need.

### 2026-12-18 (part 2): the same build fails on an L4, and the wheel was never cached

Cell 2 failed in a new session with `MISSING mamba-ssm`, and Cell 6 then raised
`ModuleNotFoundError: No module named 'mamba_ssm'`. The GPU had changed from the A100 the project
has always used to an **L4**. Two independent faults, both now fixed.

**The real cause: one wheel succeeding was hiding the other one's failure.** Cell 2 passed both
CUDA packages to a single `pip wheel` call and then gated its retry on `if not built:`, where
`built` was every compiled wheel in the output directory. `causal-conv1d` compiles against torch
2.14 and `mamba-ssm` does not, so a `causal_conv1d` wheel always landed on disk, `built` was never
empty, and the **C++20 patched-source retry -- the step that actually makes mamba-ssm compile --
never ran**. The cell printed `OK causal-conv1d / MISSING mamba-ssm` on two different GPUs with no
retry attempted either time. Each package is now built on its own, judged on its own wheel, and
retried from its own `SOURCE_REPO`; the last-resort `pip install` targets only what is still
missing. *An earlier version of this entry blamed memory. The identical failure on an A100 with
~83 GB ruled that out.*

**A memory guard went in anyway, and is still worth having.** `setup.py` compiles nine
`selective_scan_*.cu` units (lines 250-260) for the seven architectures at lines 182-199,
`append_nvcc_threads` (line 125) runs four of those at once inside every `nvcc`, and ninja starts
one `nvcc` per CPU. Cell 2 now derives `MAX_JOBS` from the machine's own RAM
(`SC_PAGE_SIZE * SC_PHYS_PAGES / 8 GB`, capped at the CPU count) and pins `NVCC_THREADS=2`: 2 jobs
on 22.5 GB, 10 on 83.5 GB.

**The cell now prints its own failure.** On a failed build it reports the log lines naming an error
plus the last 25 lines, *then* copies the full log to Drive. Fetching that log by hand cost two
sessions in which the cause was visible on disk the whole time.

**The compiled wheel had never reached Drive.** The cache held
`mamba_ssm-2.3.2.post1-py3-none-any.whl`, correctly ignored as kernel-less, and a good
`causal_conv1d-1.7.0-cp313-cp313-linux_x86_64.whl` -- but not the 349 MB compiled mamba wheel built
on 2026-12-17. That wheel was built by hand into `/content/wheels` and installed from there, so the
caching code at the end of Cell 2's build branch never ran; on the next session the cell took its
`already importable, nothing to do` branch, which also never reaches that code, and `/content/wheels`
died with the VM. The hour had to be paid twice. Cell 2 now runs a **backfill on every path through
it**: whenever a CUDA package imports but the cache holds no wheel carrying kernels for it, it copies
one from `/content/wheels` or the pip cache, and falls back to `pack_snapshot` of the installed files
when no wheel survives anywhere. Verified against a fake Drive tree reproducing the exact cache
contents observed: backfills the missing wheel, leaves the existing one untouched, is silent on a
second run, snapshots when no wheel exists, and does not raise when Drive is unmounted.

**The L4 is not a correctness problem, only a speed one.** `setup.py` targets sm_75, sm_80, sm_87
and sm_90 upward; the L4 is sm_89, which is not in the list, but CUDA cubins are forward-compatible
across minor revisions within a major, so the sm_80 kernels run on it. What the L4 does change is
every hour estimate in this file and in Cell 19a, all of which come from A100 runs. The L4 has
roughly a fifth of the A100's memory bandwidth (~300 GB/s against ~1,555 GB/s), which matters most
for Mamba, the one model here that is bandwidth-bound. The ~11.5 GPU-hour resume plan should be read
as 30 hours or more on an L4.

**Operational note worth keeping:** changing the Colab runtime type gives a brand-new VM. Every pip
install is gone, `/content/work` is empty and Drive must be remounted. Cell 2 is not optional after
a hardware change. *Restart session* keeps installed packages; *Change runtime type* does not.

*(Add a new dated entry here at the end of each work session.)*

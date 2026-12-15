# What Can a Plot Reveal?

**Detection vs. diagnosis in standard ML diagnostic plots: which model failures each plot can show, and whether AI
readers see them.**

[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](requirements.txt)
[![Plot dataset: CC BY 4.0](https://img.shields.io/badge/plot%20dataset-CC%20BY%204.0-lightgrey.svg)](https://github.com/Akhilesh-Vangala/what-can-a-plot-reveal/releases/tag/dataset-v1)

Practitioners and AI agents check classifiers by looking at standard plots: loss curves, reliability diagrams,
confusion matrices, ROC curves. This project measures which failures each plot can actually reveal, and whether
readers find what is there. For the controlled study we train 38,400 classifiers (19,200 each on simulated and real
data), plant one of six known failures in most of them, render nine standard diagnostic plots from exact mark tables, bound the evidence each plot carries
with statistical benchmarks, and compare vision-language-model readers against those bounds. The central distinction
is **detection** (something is wrong) versus **diagnosis** (which failure it is).

![Evidential map](figures/fig2_evidential_map.png)

*The evidential map (strongest severity, both data sources): for every failure × plot cell, whether the plot carries
enough evidence to diagnose the failure (identifiable), only to detect it (detect-only), or neither (blind). Numbers are
the benchmark's detection AUC (B1*); in blind cells, = marks a plot identical to the healthy twin's, ≈ no detectable
difference (two-sample test), and unmarked cells a weak signal (a difference exists, but no estimator reaches AUC 0.70);
the outlined cell is blind for B1* but detected by the larger image benchmark B3 (distribution shift on
precision–recall, real data). The class-imbalance × ROC cells are detected from the exact plotted values, whose TPR steps
give the number of test positives; from the image alone, B2 reaches 0.80 (simulated) and 0.59 (real).*

## Key findings

- **Plots detect more than they diagnose.** 10 / 9 failure × plot cells (simulated / real data) are detect-only, and
  every single plot diagnoses 0.14–0.45 worse (balanced accuracy) than the full model state. The nine plots together
  carry almost everything the full model state does (0.82 / 0.79 vs. 0.81 / 0.79).
- **Design choices change the evidence.** Drawing bin sizes on the reliability diagram raises class-imbalance
  detection by 0.25–0.33; row-normalizing the confusion matrix lowers diagnosis.
- **AI readers diagnose near chance** (0.142–0.165 on simulated and 0.135–0.160 on real data, against 0.416–0.458 for
  the image benchmark; at most 0.18 under every prompt control). Even blatant failures are rarely both detected and named:
  no reader passes more than one of five. Their answers follow the plot type: four of five readers call every healthy
  loss curve "overfitting".
- **Separating reading from judging helps.** Four of five read loss-curve values almost exactly (r = 0.95–1.00);
  letting them only read values while a fixed rule diagnoses raises every reader's balanced accuracy by 0.05–0.15
  (0.12–0.15 if unusable direct answers count as wrong; all 95% CIs exclude zero).
- **The map transfers to real failures.** On 26 verified real-world cases it predicts whether a plot detects the
  failure in 71% of 234 case–plot pairs; detection transfers better than diagnosis.

## Contents

- [Research questions and hypotheses](#research-questions-and-hypotheses)
- [Data](#data)
- [Method](#method)
- [Repository structure](#repository-structure)
- [Reproducing](#reproducing): installation, data, figures, every report, full run
- [Results](#results): plots, readers, frontier reader, mixed-effects model, robustness, real-world check, plot guide,
  figures, where each result is
- [Notes on the runs](#notes-on-the-runs) and [limitations](#limitations)
- [About](#about) and [license](#license)

## Research questions and hypotheses

- **RQ1.** For each ML failure × diagnostic plot, can the plot reveal *that* a model failed (detection) and *which*
  failure (diagnosis)?
- **RQ2.** Do AI readers use the evidence a plot carries?
- **RQ3.** Do design choices and interventions (evidence badges, companion views) change what a plot carries and what
  readers do?

Eight hypotheses were fixed on 2026-10-11, after development runs with separate models and before the confirmatory run
(models trained 2026-10-12/13), with their tests:
bootstrap CIs over held-out test models (300–1,000 resamples), paired bootstrap for differences, χ² for H6, an equivalence
test (TOST, margin 0.03) for H8b, and Holm correction within each hypothesis family. H1–H6 are tested on both data
sources, H7–H8 on simulated data.

| | Prediction | Result |
|---|---|---|
| H1 | Theory-predicted blind spots: miscalibration cannot be detected on ROC, precision–recall, confusion matrix and accuracy curves; class imbalance and distribution shift not on loss and accuracy curves | **Not supported**: 7 of 8 predicted cells are at chance (95% CI includes 0.5) on simulated data, 6 of 8 on real data. Class imbalance leaves a signal in the learning curves: accuracy curves AUC 0.59 (simulated); loss curves 0.58 and accuracy curves 0.73 (real, a detect-only cell) |
| H2 | Detection ≠ diagnosis: ≥ 3 cells are detected but not diagnosed, and every single plot diagnoses worse than the full model state | **Supported**: 10 / 9 detect-only cells; every plot 0.14–0.45 below the full state |
| H3 | Miscalibration is detected better from the full model state than from the reliability diagram | **Supported**: +0.17 / +0.16 AUC |
| H4 | Bin sizes on the reliability diagram raise class-imbalance detection and overall 7-way diagnosis; row-normalizing the confusion matrix lowers 7-way diagnosis | **Supported**: detection +0.33 / +0.25 AUC, diagnosis +0.10 / +0.14; row-normalizing −0.065 / −0.049 |
| H5 | Every AI reader diagnoses worse than the image benchmark B2 on the same items | **Supported** for all five readers on both sources |
| H6 | On healthy models, a reader's answer depends on the plot type ("overfitting" on healthy loss curves) | **Supported** for all five readers on both sources |
| H7 | Readers stay below B2 (a) with one labelled example per state and (b) with the plotted values given as text | **Supported** for the three control readers |
| H8 | Companion views raise the benchmark (a) and leave the readers unchanged (b); evidence badges steer readers' answers (c) | **Not supported**: (a) holds on all five plots, (b) for 3 of 4 readers, (c) for 2 of 4 |

All directional tests survive Holm correction. Report: [`CONFIRM_RESULTS.md`](code/runs/confirm_synthetic/CONFIRM_RESULTS.md),
[`HOLM.md`](code/runs/confirm_synthetic/HOLM.md).

## Data

The study uses **simulated and real tabular data**. In the controlled study the failures are planted by the code on
both data sources, so the true state of every model is known; in the real-world check the failures come from real
practices.

| Data | Source | Used for |
|---|---|---|
| Simulated binary classification | `sklearn.datasets.make_classification`: 20 features (5–10 informative, 2 redundant, 2 clusters per class), class separation 0.6–1.2, 1–5% label flips; a new draw for every model | Controlled study, 19,200 models (`code/runs/confirm_synthetic/`) |
| MagicTelescope | Real: UCI MAGIC Gamma Telescope via OpenML (`MagicTelescope`, version 1); 19,020 events, 10 features, hadron (35%) vs. gamma | Controlled study, 19,200 models (`code/runs/confirm_magic/`) |
| 17 real OpenML datasets | airlines, bank-marketing, blood-transfusion-service-center, coil2000, covertype, credit-g, diabetes, eeg-eye-state, electricity, kc1, mammography, ozone-level-8hr, pc1, pc4, qsar-biodeg, spambase, wilt (OpenML version 1; wilt version 2) | Real-world check, 26 verified cases (`code/runs/realworld/`) |
| Plot dataset (produced here) | [Release `dataset-v1`](https://github.com/Akhilesh-Vangala/what-can-a-plot-reveal/releases/tag/dataset-v1): about 14,800 rendered plots per data source with `labels.csv`; CC BY 4.0 | The plots the AI readers diagnosed |

**Models.** Each model is a two-layer MLP binary classifier (100 epochs) with 500 validation and 1,000 test rows.
Healthy models have 1,500–2,500 training rows and vary in data difficulty, training size, width (16–32 units),
regularization, learning rate and base rate (0.45–0.55); on MagicTelescope each model also gets its own row sample and
drops 0–2 random features. Per data source: 3,000 healthy models and 900 per failure × severity level (6 failures × 3
levels), split 60 / 20 / 20 by model for the benchmarks.

**Planted failures** (one severity knob each; three levels calibrated so a full-state detector reaches 5-fold CV AUC
0.65 / 0.80 / 0.95): overfitting (more capacity, less data, less regularization), miscalibration (scaled logits),
label noise (flipped labels), class imbalance (subsampled positives), data leakage (a feature that encodes the label,
with a clean deployment set) and distribution shift (shifted test features).

**Real-world failures** (no knob; each case pairs a failing model with a control trained on the same dataset without the
practice, 20 models each, and counts only if a pre-set statistic confirms the failure): temporal or location shift (training on early
rows or one region, testing on later rows or another), natural class imbalance (2–12% positives), oversampling the
minority class in training only (miscalibration), oversampling before the train / test split (leakage), and a
256-unit network without regularization on 300–400 rows (overfitting). 26 of 31 cases pass; 5 are excluded (madelon
feature-selection leakage, temporal shift on ozone, miscalibration on wilt, leakage on mammography and on wilt).
Details: [`realworld/report.md`](code/runs/realworld/report.md), [`cases.json`](code/runs/realworld/cases.json).

All OpenML data is downloaded by `code/get_data.py` and used under the terms listed on OpenML; nothing is copied into
this repository.

## Method

| Component | What it is |
|---|---|
| Plots (9) | Loss curves, accuracy curves, reliability diagram, reliability diagram with bin sizes, confusion matrix (counts / row-normalized), ROC, precision–recall, validation-vs-test score histogram; rendered from exact mark tables, neutral titles |
| Benchmarks | B0 = full model state; B1 = exact plotted values (mark table); B2 = ResNet-18 on the rendered image; B1* = validation-best of B1 and B2; B3 = ConvNeXt-Tiny at native resolution (robustness check). Detection AUC and 7-way balanced diagnosis accuracy (prior-corrected), bootstrap CIs |
| Evidential map | Each failure × plot cell is identifiable (AUC ≥ .70, recall ≥ .50), detect-only (AUC ≥ .70, recall < .50) or blind. Blind cells are graded: identical to a healthy twin's plot, no difference found (kernel two-sample test), or weak signal |
| Readers | Five open vision-language models: Qwen2.5-VL 7B / 32B, InternVL3 8B / 38B, LLaVA-OneVision 7B (vLLM, temperature 0). Claude Opus 5.5 as an exploratory frontier reader, added after the confirmatory run |
| Reader tasks | 7-way diagnosis (healthy or one of six failures); healthy vs. failing (detection AUC); two-plot forced choice (which model fails); value extraction |
| Controls | Few-shot (one labelled example per state), values-as-text, no-plot baseline, value-reading probe, positive control with blatant failures, evidence badges and companion views, prompt paraphrase and describe-first |
| Statistics | Bootstrap and paired-bootstrap CIs, Holm correction; reader correctness modelled with a logistic GEE and a mixed-effects model (lme4) |

## Repository structure

```
code/
  plotreveal/                models and failures (world), mark tables and rendering (plots), benchmarks, seeds
  get_data.py                download and verify every dataset (OpenML; optional plot dataset)
  run_study.py               main study: calibrate severities, train, render, benchmarks B0/B1, reader item sets
  interventions.py           evidence badges and companion views (H8)
  make_positive.py           positive control and value probe
  realworld.py               real-world cases;  rw_transfer.py  map transfer to real models
  certify_blind.py           healthy-twin test;  review_prepare.py  two-sample tests, binary and 2AFC reader items
  rtr.py, rtr_prepare.py     read-then-reason (readers read values, a fixed rule diagnoses)
  prepare_sets_annotated.py  plot-set benchmark and values-printed designs (annotate.py)
  claude_read.py             frontier reader (Anthropic Message Batches API)
  score_*.py, glmm.R         scoring; holm_confirm.py, blind_sensitivity.py, robustness_checks.py, saturation_report.py,
                             redesigns.py, exploratory_analyses.py, export_map.py, plot_guide.py, guide_check.py
  rebuild_features.py        rebuild the healthy and strongest-severity training models from seeds (verified)
  make_dataset.py            plot dataset release
  runs/                      results: every reader answer, benchmark result and report (images are not stored)
figures/                     figures 1–9 (numbered as in the project report) and S1–S2 as PDF and PNG (make_figures.py);
                             explorer_capture.png is the screenshot used in figure 9
hpc/                         Slurm jobs: environment setup, bundle builder, job generator, launcher, vLLM reader,
                             image benchmarks B2/B3
requirements.txt             tested versions
```

## Reproducing

### Installation

Python 3.13 with the versions in [`requirements.txt`](requirements.txt); with them every stored report reproduces
exactly.

```bash
git clone https://github.com/Akhilesh-Vangala/what-can-a-plot-reveal.git
cd what-can-a-plot-reveal
pip install -r requirements.txt
```

On macOS, conda-forge works where the scipy wheel does not load; the mixed-effects model also needs R with lme4:

```bash
conda create -y -n visml -c conda-forge python=3.13 numpy=2.1.3 pandas=2.2.3 scikit-learn=1.6.1 scipy=1.15.2 \
  statsmodels=0.14.4 matplotlib=3.10.0 joblib pillow
conda create -y -p ~/.venvs/visml-r -c conda-forge r-base=4.4 r-lme4 r-jsonlite     # mixed-effects model
```

### Data

```bash
cd code
python get_data.py            # MagicTelescope and the 18 real-world datasets from OpenML (cached by scikit-learn)
python get_data.py --plots    # optional: the plot dataset, 2 zips, 326 MB, checksum-verified, into code/data/
```

The simulated data needs no download: `run_study.py` generates it from seeds. Reader answers, benchmark results and
reports are stored in `code/runs/`. On macOS, OpenML downloads may need `export SSL_CERT_FILE=/etc/ssl/cert.pem`.

### Figures

One script draws all figures from the stored results (about 10 seconds, no download). Figures 1–9 have the numbers and
content of the figures in the project report; S1 and S2 are supplementary and not in the report.

```bash
cd figures
python make_figures.py          # all figures
python make_figures.py 2 4 S1   # only Figures 2, 4 and S1
```

Two figures need more than the stored results: Figure 1 retrains one model from its seed and renders its nine plots, and
Figure 9 adds the numbered callouts to `explorer_capture.png`, a screenshot of the
[Plot Evidence Explorer](https://akhilesh-vangala.github.io/plot-evidence-explorer/). The report uses these PDF files
unchanged.

### Every report (CPU only, about 70 minutes on a 10-core laptop)

`code/runs/` holds every reader answer and benchmark result, so all reports, the figures and the plot guide are
rebuilt from it. The two steps that need model features regenerate them from seeds (`rebuild_features.py`, checked
against stored values of the original run; `realworld.py`, which uses the OpenML datasets). Run on a fresh clone,
these commands reproduce every stored report and figure (PNG and PDF) byte for byte:

```bash
cd code
python score_confirm.py runs/confirm_synthetic runs/confirm_magic
python holm_confirm.py runs/confirm_synthetic/CONFIRM_RESULTS.md
RSCRIPT=~/.venvs/visml-r/bin/Rscript python score_secondary.py runs/confirm_synthetic runs/confirm_magic   # ~17 min
python score_review.py runs/confirm_synthetic runs/confirm_magic       # ~10 min
python score_sets_annotated.py runs/confirm_synthetic runs/confirm_magic
python score_positive.py runs/positive runs/confirm_synthetic
python score_variants.py runs/confirm_synthetic
python rebuild_features.py runs/confirm_synthetic synthetic          # ~11 min: training models from seeds, verified
python realworld.py --jobs 8                                         # ~5 min: real-world models and plots (OpenML)
python rw_transfer.py runs/confirm_synthetic runs/realworld                 # ~8 min
python rw_transfer.py runs/confirm_synthetic runs/realworld --proportions   # ~9 min
python score_realworld.py runs/realworld
python score_rtr.py runs/confirm_synthetic runs/positive runs/realworld
python blind_sensitivity.py runs/confirm_synthetic runs/confirm_magic
python robustness_checks.py
python saturation_report.py runs/confirm_synthetic runs/confirm_magic
python redesigns.py
python export_map.py runs/confirm_synthetic && python export_map.py runs/confirm_magic
python plot_guide.py
python guide_check.py
python exploratory_analyses.py
python score_frontier.py
cd ../figures && python make_figures.py
```

### Full run from scratch

Every model and plot is regenerated exactly from seeds (`code/plotreveal/seeds.py`), so plot images, feature arrays
and manifests are not stored here.

```bash
cd code
python run_study.py --source synthetic --name confirm_synthetic --size confirm --seed-tag confirm   # CPU, hours
python run_study.py --source magic --name confirm_magic --size confirm --seed-tag confirm
python realworld.py --jobs 8        # real-world cases (~5 min)
```

**GPU stages.** The open readers and the image benchmarks need a GPU. On a Slurm cluster: `bash hpc/make_bundle.sh`,
upload the bundle, run `hpc/run_stage.sh <stage>` (stages and configuration in [`hpc/README.md`](hpc/README.md)), copy
the answers back into `code/runs/<run>/` and re-score locally.

**Frontier reader.** `code/claude_read.py` extracts the item plots from the plot dataset (`prepare`), submits batches
(`submit`, skipping answered items) and collects the answers into `runs/<run>/frontier/` (`collect`). It needs an
Anthropic API key in `ANTHROPIC_API_KEY` or the macOS Keychain; no key is stored in this repository.

## Results

### What the plots carry

- Many plots detect a failure without diagnosing it (10 / 9 detect-only cells on simulated / real data); every single
  plot diagnoses 0.14–0.45 worse (balanced accuracy) than the full model state.
- Drawing bin sizes on the reliability diagram raises class-imbalance detection by 0.25–0.33; row-normalizing the
  confusion matrix lowers diagnosis.
- No single plot is enough, but the nine standard plots together carry almost everything the full model state
  does (0.82 / 0.79 vs 0.81 / 0.79); the best pair (reliability with bin sizes + a learning curve) reaches 0.77–0.78.

### What the AI readers do

- AI readers diagnose near chance (0.142–0.165) against 0.441–0.458 for the image benchmark (real data: 0.135–0.160
  against 0.416–0.448), and stay at most 0.18 with few-shot examples, with the exact values as text, and with reworded or
  describe-first prompts. Blatant failures are rarely both detected and named, even on their textbook plot: no reader
  passes more than one of five. Answers follow plot type: four of five readers call every healthy loss curve
  "overfitting".
- Four of five readers read loss-curve values almost exactly (r = 0.95–1.00), but not the epoch where validation loss
  is lowest (r = 0.35–0.75). Separating reading from reasoning (readers only read drawn values, a fixed rule
  diagnoses) raises every reader's balanced accuracy on the same models and plots, to 0.21–0.29 (ceiling 0.39): four
  of five readers come close to the ceiling on loss curves and confusion matrices, while reading positions and areas
  (reliability points, ROC, histograms) becomes the bottleneck. The size of the gain depends on how unusable direct
  answers (no state named, 0–27% per reader on these items) are scored: 0.05–0.15 when they are excluded, as in the
  7-way accuracies above, and 0.12–0.15 when they count as wrong; every 95% CI excludes zero under both policies
  ([`ROBUSTNESS.md`](code/runs/confirm_synthetic/ROBUSTNESS.md)).
- Readers apply textbook cues ("gap between curves", "off the diagonal") without a sense of magnitude. On the readings of
  all five plots together, the fixed rule reaches at most 0.35 (0.76 on exact values); with values printed on three of
  the plots and a rule trained on each reader's own readings, the best readers reach 0.68–0.69 (Figure 4B), while their
  direct diagnosis of the same annotated plots stays at chance.

### Frontier reader: Claude Opus 5.5 (exploratory)

Same held-out items, prompts and scoring as the open readers; not part of any hypothesis test. The model reasons
briefly before answering (effort "low") and takes no temperature setting.

| Task (benchmark = B2 / B1* on the same items; real-world row: the synthetic-trained B1) | Open readers | Claude Opus 5.5 | Benchmark |
|---|---|---|---|
| 7-way diagnosis, simulated (chance 0.14) | 0.142–0.165 | 0.172 | 0.445 |
| 7-way diagnosis, real data | 0.135–0.160 | 0.178 | 0.440 |
| Healthy vs. failing, simulated (mean AUC) | 0.50–0.54 | 0.60 (15 / 30 cells above chance) | 0.80 |
| Healthy vs. failing, real data | 0.50–0.52 | 0.54 (7 / 30) | 0.79 |
| Which of two plots fails, simulated | 0.51–0.58 | 0.64 [0.61, 0.67] | 0.79 |
| Which of two plots fails, real data | 0.50–0.52 | 0.55 [0.51, 0.58] | 0.78 |
| Real-world cases: case–plot pairs where the failure is detected | 7–17% | 64% | 57–59% |

The frontier model is better than the open readers on the simpler tasks. In the healthy-vs-failing task it does best on
overfitting on loss curves (AUC 0.93 simulated, 0.91 real) and on distribution shift (mean AUC 0.75 and 0.70), but its
7-way diagnosis stays near chance and far below the benchmark. It shows a weaker form of the plot-type bias (39% of
healthy simulated loss curves called "overfitting"). On the real-world cases it detects the failure in 64% of case–plot
pairs, with false alarms on 40% of the controls. Reports: [`code/runs/FRONTIER_RESULTS.md`](code/runs/FRONTIER_RESULTS.md),
[`realworld/frontier/REALWORLD_RESULTS.md`](code/runs/realworld/frontier/REALWORLD_RESULTS.md).

### Mixed-effects model

Reader correctness (`correct ~ plot + failure`, plus the reader) fitted both as a logistic GEE clustered by model run,
with readers as fixed effects, and as a mixed-effects model with random intercepts for run and reader (lme4). Both give the same picture: the run
random-intercept SD is 0.00 on both sources (GEE within-run correlation −0.02 / −0.04); plot effects agree within
0.02 log-odds; failure effects keep their order and are somewhat larger in the conditional model (reader SD 0.25 /
0.47), with a small overfitting effect in both (−0.14 to +0.09 log-odds). The plot × failure interaction is large (likelihood-ratio χ²(48) = 15,585
simulated, χ²(24) = 5,078 real, both p < 0.001): which plot helps a reader depends on the failure. In the
intervention data (simulated, 4 readers, 26,427 answers) an evidence badge changes the log-odds of a correct answer by
+0.16 and a companion view by −0.12. Report:
[`SECONDARY_RESULTS.md`](code/runs/confirm_synthetic/SECONDARY_RESULTS.md).

### Robustness checks

- **What "blind" means.** Of the 15 (simulated) / 17 (real) cells below AUC 0.70 for the default benchmark, 5 / 7
  are identical in tested pairs (the plotted values equal those of the failing model's healthy twin), 4 / 5 show no
  difference in a kernel two-sample test, and 6 / 4 carry a weak signal (a difference exists, but no estimator reaches
  AUC 0.70). The larger image benchmark B3 (mean AUC 0.78 / 0.76) never exceeds the earlier benchmarks by more than
  0.05; one cell becomes detectable (distribution shift on precision–recall, real data, AUC 0.72), leaving 15 / 16
  blind cells. Every simulated blind cell and 14 of 17 real ones are certified or robust (identical to the healthy
  twin, or CI upper bound and every estimator below 0.70); over 25 cutoff pairs (AUC 0.60–0.80 × recall 0.30–0.70),
  10 of 15 simulated and 13 of 17 real blind cells stay blind under all of them, the rest under 60–80%.
- **Is the 7-way task too hard?** No. On simpler tasks the open readers stay near chance while the benchmark does not:
  healthy vs. failing AUC 0.50–0.54 (benchmark 0.80 on the same items); which of two plots fails 0.51–0.58 (benchmark
  0.79). Real data gives the same result: 0.50–0.52 (benchmark 0.79) and 0.50–0.52 (benchmark 0.78).
- **What a redesign changes.** Redesigns add evidence that the readers do not use: drawing bin sizes turns class
  imbalance from blind into identifiable (AUC 0.64 → 0.97) while readers stay at 0.50; a companion plot adds 0.10–0.25
  balanced accuracy for the benchmark, none for the readers.
- **Benchmark saturation.** Two cells that bear on a conclusion still gain more than 0.03 AUC when the benchmark's
  training data grows from 50% to 100%: class imbalance on loss curves (simulated, an H1 blind-spot cell, AUC 0.56) and
  label noise on accuracy curves (real, AUC 0.698, at the 0.70 cutoff).

### Real-world check

26 verified cases on 17 public OpenML datasets, each a documented practice paired with a control trained on the same
dataset without it (5 further cases failed their pre-set verification and are excluded). The evidential map predicts
whether a plot detects the real failure in 71% of 234 case–plot pairs (72% with counts as proportions; Cohen's κ 0.39,
against 57% for always predicting "detectable"). The open readers detect the real failure in 7–17% of case–plot pairs
(benchmark 57–59%), name it on its textbook plot in 25–58% of failing models, and raise false alarms on 66–89% of the
controls; Claude Opus 5.5 (exploratory) detects 64%, names 72% and raises false alarms on 40%. Detection here uses the
probability a reader gives to the recreated failure, as the benchmark does; in the controlled study it is the total
probability given to any failure. A false alarm is a top
answer that matches no condition measured in that control model: controls are not all healthy, since 284 of the 520
carry a measured condition, mostly the dataset's natural class imbalance. Reports: [`realworld/report.md`](code/runs/realworld/report.md),
[`TRANSFER.md`](code/runs/realworld/TRANSFER.md), [`REALWORLD_RESULTS.md`](code/runs/realworld/REALWORLD_RESULTS.md).

### Which plot for which failure

The evidential map condensed into one table: [`code/runs/PLOT_GUIDE.md`](code/runs/PLOT_GUIDE.md). Checked on the
verified real-world failures, which the guide never saw: for the 21 cases whose failure has a diagnosing plot, the
recommended plot detects the real failure in 16 and also names it in 13 (7 of 8 on the original ten cases, 6 of 13 on
the added ones); plots listed as "cannot show" still detect a difference in 15 of 70 case–plot pairs but name the failure
in only 2. Of the 8 misses, 7 are
overfitting or leakage cases: in three overfitting cases the recommended plot detects the failure but the
synthetic-trained benchmark assigns another label; in the other five it does not detect the real failure. On real
data, detection transfers better than diagnosis. A naming rate is always read together with its detection AUC
([`GUIDE_CHECK.md`](code/runs/realworld/GUIDE_CHECK.md)).

### Figures

Figures 1–9 are numbered as in the project report.

| Figure | What it shows |
|---|---|
| [1](figures/fig1_nine_plots.png) | The nine diagnostic plots, for one held-out healthy model, drawn as for the AI readers |
| [2](figures/fig2_evidential_map.png) | Evidential map: detection AUC and label of every failure × plot cell, both data sources |
| [3](figures/fig3_diagnosis_by_plot.png) | Diagnosis accuracy of each single plot vs. the full model state and the AI readers |
| [4](figures/fig4_sets_and_readers.png) | Diagnosis from sets of plots; readers from direct diagnosis to reading + rule (unusable direct answers count as wrong) |
| [5](figures/fig5_design_variants.png) | Effect of two design variants (bin sizes on the reliability diagram, row-normalized confusion matrix) |
| [6](figures/fig6_stereotypes.png) | Most common reader answer on healthy models, per plot type (hatched: the reader's top probability was tied across states, so the answer names no single state) |
| [7](figures/fig7_positive_probe.png) | Positive control (blatant failures) and value-reading probe |
| [8](figures/fig8_read_then_reason.png) | Direct diagnosis (unusable answers excluded) vs. reading values with a fixed rule, per plot |
| [9](figures/fig9_explorer.png) | The Plot Evidence Explorer: miscalibration on the reliability diagram |
| [S1](figures/figS1_readers_controls.png) | Supplementary: readers under prompt controls; answers unchanged when the plot is hidden |
| [S2](figures/figS2_realworld.png) | Supplementary: real-world check, map vs. real detection; readers on real failures |

Each figure is also stored as a vector PDF in [`figures/`](figures/).

### Where each result is

| Question | Report (under `code/runs/`) | Script |
|---|---|---|
| Hypotheses H1–H8, Holm correction | `confirm_synthetic/CONFIRM_RESULTS.md`, `HOLM.md` | `score_confirm.py`, `holm_confirm.py` |
| No-plot baseline, over-claiming, GEE and mixed-effects model | `confirm_synthetic/SECONDARY_RESULTS.md` | `score_secondary.py`, `glmm.R` |
| Blind cells: healthy twins, two-sample tests, B3, simpler reader tasks | `REVIEW_RESULTS.md`, `confirm_*/CERTIFIED_BLIND.md` | `score_review.py`, `certify_blind.py` |
| Cutoff sensitivity of the map | `BLIND_SENSITIVITY.md` | `blind_sensitivity.py` |
| Benchmark saturation | `confirm_synthetic/SATURATION.md` | `saturation_report.py` |
| Positive control and value-reading probe | `positive/POSITIVE_RESULTS.md` | `make_positive.py`, `score_positive.py` |
| Prompt variants (paraphrase, describe-first) | `confirm_synthetic/VARIANTS_RESULTS.md` | `score_variants.py` |
| Read-then-reason | `confirm_synthetic/RTR_RESULTS.md` | `rtr.py`, `rtr_prepare.py`, `score_rtr.py` |
| Read-then-reason minus direct diagnosis (paired, with CIs), map cutoffs | `confirm_synthetic/ROBUSTNESS.md` | `robustness_checks.py` |
| Plot sets; values printed on the plot | `confirm_synthetic/SETS_ANNOTATED_RESULTS.md` | `prepare_sets_annotated.py`, `score_sets_annotated.py` |
| Rule trained on each reader's own readings | `confirm_synthetic/EXPLORATORY_ANALYSES.md`; Figure 4B | `exploratory_analyses.py`, `figures/make_figures.py` |
| Why readers fail (cues, real-world false alarms, plot sets) | `confirm_synthetic/EXPLORATORY_ANALYSES.md` | `exploratory_analyses.py` |
| What each redesign changes | `REDESIGNS.md` | `redesigns.py` |
| Real-world cases: verification, map transfer, readers, re-read check | `realworld/report.md`, `TRANSFER.md`, `TRANSFER_PROP.md`, `REALWORLD_RESULTS.md` | `realworld.py`, `rw_transfer.py`, `score_realworld.py` |
| Plot guide and its check on real failures | `PLOT_GUIDE.md`, `realworld/GUIDE_CHECK.md` | `plot_guide.py`, `guide_check.py` |
| Frontier reader | `FRONTIER_RESULTS.md`, `realworld/frontier/REALWORLD_RESULTS.md` | `claude_read.py`, `score_frontier.py` |
| Evidential map as data | `confirm_*/evidential_map.json` | `export_map.py` |
| Figures 1–9, S1, S2 | `figures/` | `figures/make_figures.py` |

## Notes on the runs

- **Mixed-effects model.** The first, variational fit did not finish; the logistic GEE is the main model and the
  mixed-effects model (lme4) is reported next to it, with the same conclusions. The plot × failure × condition model
  is not identifiable (several failure × condition cells have no correct answer), so condition enters as a main effect.
- **Real-world readers.** The ten original cases were read in October on A100 GPUs, the 16 added cases in November on
  L40S GPUs with vLLM 0.34. On 40 original items re-read with the November setup, 28 answers were identical and 25 of
  26 named the same state; no-answer rates match (34% vs 32% for Qwen2.5-VL-7B; re-read check in
  `REALWORLD_RESULTS.md`). The map transfer was recomputed for all 26 cases in one run, with the training features
  rebuilt from seeds (`rebuild_features.py`); for the original ten cases this differs slightly from the first fit, which
  is not stored here (map labels identical, mean absolute AUC difference 0.011, 2 of 90 pairs cross 0.70).
- **Reader timing on real data.** The items of every task were fixed before any reader answered, but not all readers
  answered at once: on MagicTelescope, LLaVA-OV-7B and InternVL3-38B answered the 7-way items on 2026-11-12 (stage
  `finish_real`), the other three readers on 2026-10-13; the healthy-vs-failing and two-plot tasks ran 2026-11-03 to
  2026-11-14.
- **Prompt settings.** InternVL3-8B's context was raised from 16,384 to 32,768 tokens during the confirmatory run,
  because the 8-image few-shot prompts need about 27k tokens; the code holds the final setting. Qwen2.5-VL-32B's describe-first answers exceeded the 600-token limit in 84% of items and were re-run
  with a 1,500-token limit.
- **Frontier reader.** Claude Opus 5.5 was added after the confirmatory run; it is exploratory and outside every
  hypothesis test and Holm family.
- **Formative review.** Five written reviews (three industry ML practitioners, two PhD students) answered structured
  questions on 12 plots, a matched pair with identical plotted values and a prototype interactive map; reported
  qualitatively, responses kept private.

## Limitations

The prompt controls (few-shot, values as text, paraphrase, describe-first) were run on simulated data with three
readers (Qwen2.5-VL 7B / 32B, InternVL3-8B). In the controlled study, InternVL3-38B (both sources) and all readers on
MagicTelescope read only the five core plots, without a no-plot baseline; in the real-world check every reader read
all nine plots. The real-world cases recreate documented practices on public data rather than sampling real projects,
and there is no real-world label-noise case; they are judged with a benchmark trained on simulated models, which
detects real failures better than it names them. One frontier model was tested, after the confirmatory run. The
formative review is five written responses, not observed sessions.

## About

This project was developed for the course Visualization for Machine Learning (DS-GA 3001) at New York University,
Fall 2026.

**Authors:** Akhilesh Vangala, Lucas Yao, Sanvi Jagtap.

## License

Code: MIT, © 2026 Akhilesh Vangala, Lucas Yao, Sanvi Jagtap ([`LICENSE`](LICENSE)). Plot dataset release: CC BY 4.0.

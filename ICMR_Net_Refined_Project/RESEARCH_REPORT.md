# Research Report: ICMR-Net --- Interruption-Conditioned Memory and Resumption Network

*This report describes the refined notebook and the previously
documented executed run. Re-running the notebook regenerates the metrics
and may change the results. Always interpret report values alongside the
outputs produced by the same execution.*

## Abstract

This exploratory study investigates whether post-interruption
prospective-memory (PM) performance can be estimated from information
available before a media interruption. We use the DaRUS dataset (DOI
10.18419/DARUS-3327; CC BY 4.0; N=60) and define separate prospective
prediction tasks and exploratory concurrent analyses to prevent
post-outcome information from entering the forecasting feature set. In
the previously documented run, Random Forest (MAE=0.141, R²=0.403) and
ICMR-Net (MAE=0.153, R²=0.320) performed better than the mean-predictor
baseline (MAE=0.237) for post-interruption PM accuracy. These results
are internal cross-validation estimates from a small sample, not
evidence of external validity. Trial-level analyses showed
condition-specific pre-to-post patterns, including a negative
interaction for TikTok and a positive interaction for Twitter relative
to rest. These findings are exploratory and require replication. The
network includes two trained heads (PM accuracy and reaction time) and
three dormant resumption/completion heads, which are not trained because
the dataset contains no corresponding labels.

## 1. Introduction

Media interruptions may affect the ability to carry out a previously
formed intention, a process studied under the broader construct of
prospective memory. The Zeigarnik Effect concerns memory for unfinished
tasks, while the Ovsiankina Effect concerns resumption of interrupted
tasks. The present dataset and task do not manipulate completed versus
unfinished tasks and do not measure task resumption. These constructs
are therefore outside the empirical scope of this analysis.

## 2. Research questions

-   **RQ1:** Can post-interruption PM accuracy be estimated from
    information available before the interruption?
-   **RQ2:** Which pre-interruption behavioural and trait features are
    associated with predictive performance?
-   **RQ3:** Does assigned interruption-condition information add value
    beyond other pre-interruption features?
-   **RQ4:** How does ICMR-Net perform relative to conventional
    regression baselines under the documented evaluation protocol?
-   **RQ5:** How stable are the estimates across participant-grouped
    cross-validation splits?
-   **RQ6:** What additional design and measurements would be required
    to investigate task resumption and the Zeigarnik/Ovsiankina effects
    directly?

## 3. Data

The analysis uses the DaRUS dataset, DOI 10.18419/DARUS-3327, licensed
CC BY 4.0. The shared dataset contains 60 participants across four
between-subjects interruption conditions: rest, TikTok, YouTube, and
Twitter (15 participants per condition). PM and lexical-decision task
measures are available before and after interruption, together with
questionnaire and drift-diffusion measures. See `DATA_DICTIONARY.md` for
the feature-level timing audit.

## 4. Methods

### 4.1 Analysis tasks and leakage audit

The **Primary** task estimates post-interruption PM accuracy using
assigned condition and pre-interruption features only. The **Secondary**
task estimates post-interruption PM reaction time using the same
pre-interruption information. The **Exploratory/concurrent** analysis
may use post-interruption covariates and is not interpreted as
forecasting.

Post-interruption measurements, post-minus-pre change variables, and the
interruption-engagement item identified as post-interruption-only are
excluded from the prospective feature sets. The notebook includes
code-level checks to guard this separation.

### 4.2 Statistical analyses

The notebook includes participant-level ANCOVA and trial-level GEE
analyses. The ANCOVA models post-interruption PM accuracy with
pre-interruption accuracy and interruption condition. The GEE models
trial correctness as a function of phase, condition, and their
interaction, with participant-level clustering.

### 4.3 Predictive models

The notebook compares a mean-predictor baseline, regularised linear
regression, Random Forest, XGBoost (when available), SVR, a small MLP,
and ICMR-Net. Evaluation uses participant-grouped repeated
cross-validation. Preprocessing and hyperparameter selection are
intended to be fitted using training-fold data only. The notebook
records MAE, RMSE, and R².

### 4.4 Interpreting repeated-CV intervals

The reported 2.5th--97.5th percentiles across repeated fold assignments
are **split-sensitivity intervals**. They describe variation associated
with the sampled cross-validation partitions. They are not
population-level 95% confidence intervals and should not be presented as
such.

Model comparisons also require care: conventional baselines and ICMR-Net
may use different repeat counts and split realisations. Unless
predictions are evaluated on matched outer folds, differences between
their summary metrics do not constitute a fully paired comparison. An
observed advantage over another model does not, by itself, isolate the
causal contribution of the architecture.

### 4.5 ICMR-Net architecture

A shared two-layer MLP encoder feeds five output heads: PM accuracy and
PM reaction time, which are trained on observed labels, plus resumption
probability, time-to-resumption, and completion probability, which
remain dormant. Masked losses are used to ensure that heads without
labels do not contribute training loss or gradients. Synthetic-tensor
tests validate architectural behaviour only; they do not establish
predictive validity for the dormant heads.

## 5. Results from the previously documented run

The following values reproduce the results previously recorded for the
project. They should be checked against the CSV files generated by the
exact notebook run being reported.

### 5.1 Primary task: post-interruption PM accuracy

  Model                MAE   Split-sensitivity interval    RMSE       R²
  ---------------- ------- ---------------------------- ------- --------
  Random Forest      0.141             \[0.139, 0.143\]   0.207    0.403
  ICMR-Net           0.153             \[0.146, 0.173\]   0.221    0.320
  XGBoost            0.154             \[0.149, 0.160\]   0.220    0.326
  SVR (RBF)          0.166             \[0.166, 0.166\]   0.226    0.285
  Ridge              0.198             \[0.198, 0.198\]   0.375   -0.968
  Mean predictor     0.237             \[0.237, 0.237\]   0.272   -0.032

In this run, Random Forest, XGBoost, and ICMR-Net had lower MAE than the
mean-predictor baseline. Ridge did not outperform the floor. These are
exploratory internal-CV results on a small dataset. The
split-sensitivity intervals are not confidence intervals.

### 5.2 Feature-group and architecture comparisons

The previously documented ablation suggested that condition-only
features performed strongly under the linear baseline, while the full
feature set with ICMR-Net achieved a lower MAE than the full feature set
with Ridge. This pattern is hypothesis-generating. If model families use
different repeat counts or non-matched folds, the comparison does not
isolate the architecture effect. A stronger test would use identical
outer folds, the same eligible participants, and a prespecified paired
comparison of out-of-fold predictions.

### 5.3 Statistical analyses

The previous run reported a significant adjusted TikTok contrast in the
ANCOVA relative to rest, while the YouTube and Twitter participant-level
contrasts were not statistically significant. In the trial-level GEE,
the post-by-TikTok interaction was negative and statistically
significant; the post-by-Twitter interaction was positive and
statistically significant; and the post-by-YouTube interaction was not
statistically significant.

The Twitter direction is not explained by the available data and should
not be given a substantive interpretation without replication. The three
condition contrasts were not adjusted for multiple comparisons in the
documented run. The estimates are exploratory, not confirmatory.

### 5.4 Secondary task: PM reaction time

The previous report described Ridge as the best-performing model for
post-interruption PM reaction time on the log-seconds scale (MAE=0.115,
R²=0.295), with other models close behind. Verify this value against
`outputs/metrics/secondary_rt_results.csv` from the same run before
publication.

## 6. Resumption Dynamics component

The resumption probability, time-to-resumption, and completion
probability heads are implemented as dormant architecture components.
The current dataset contains no observed resumption or completion
labels, so these heads are not trained and have no meaningful predictive
performance.

Future time-to-resumption modelling must account for right-censored
observations using a suitable survival-analysis objective and
censoring-aware evaluation. An ordinary regression loss on observed
event times is not sufficient. The proposed schema in
`templates/resumption_label_schema.csv` is a starting point for future
data collection, not evidence that such data have already been
collected.

## 7. Discussion and limitations

-   The study estimates post-interruption PM outcomes from
    pre-interruption information in one specific task paradigm.
-   N=60 (15 participants per condition) limits statistical power and
    predictive generalisation.
-   Repeated cross-validation reuses the same participants; it is not a
    substitute for external validation.
-   The documented split-sensitivity intervals are not population
    confidence intervals.
-   Differences between model summaries should not be treated as paired
    comparisons unless the same outer folds and participants were used.
-   No demographic subgroup audit is possible from the four shared CSV
    files.
-   Multiple condition contrasts were not adjusted for multiplicity in
    the documented run.
-   No task-resumption or task-completion outcomes are available.
-   The project does not test the Zeigarnik or Ovsiankina effects.

## 8. What a direct resumption study would require

A direct study should define a task-completion manipulation (completed
versus interrupted/unfinished), provide a standardised opportunity to
resume, and record whether and when resumption occurs. It should capture
censoring when participants do not resume within the observation window,
and record task completion after resumption. The protocol should be
ethically reviewed, consented, and ideally preregistered. Time-to-event
outcomes should be analysed with survival methods; binary
resumption/completion outcomes require appropriate classification
objectives and evaluation. These data are not present in the current
DaRUS files.

## 9. References

-   DaRUS dataset and associated study: DOI
    [10.18419/DARUS-3327](https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi%3A10.18419%2FDARUS-3327),
    CC BY 4.0.
-   Optional secondary dataset referenced in the original project
    materials: PsychArchives, DOI 10.23668/psycharchives.8144. It was
    not used in the documented execution.
-   Questionnaire and instrument descriptions should be cited using the
    original instrument publications and the source study documentation.

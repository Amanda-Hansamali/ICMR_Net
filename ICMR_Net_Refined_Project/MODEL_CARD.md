# Model Card — ICMR-Net

## 1. Model Overview

**Model name:** ICMR-Net (Interruption-Conditioned Memory and Resumption Network)

**Model status:** Research prototype / portfolio artefact. Not validated or approved for clinical, educational, workplace, commercial, or other real-world decision-making.

ICMR-Net is a compact multi-task neural network developed to investigate whether prospective-memory (PM) performance following a media interruption can be estimated using information available before the interruption.

The model was developed and evaluated using a single publicly available dataset containing 60 participants (N=60). Its findings are exploratory and should not be interpreted as evidence of generalisable predictive performance.

The reported performance metrics refer to the previously executed experiment and are stored in `outputs/metrics/`. Re-executing the refined notebook regenerates these artefacts. Results may vary slightly due to stochastic training, software versions, hardware, and execution conditions.

## 2. Intended Use

ICMR-Net is intended exclusively for research, experimentation, and academic demonstration.

Its intended uses include:

- Demonstrating a leakage-audited, participant-grouped machine-learning pipeline for small psychological datasets.
- Investigating the relationship between pre-interruption characteristics and subsequent prospective-memory performance.
- Comparing conventional machine-learning models with a compact shared-encoder multi-task neural architecture.
- Demonstrating masked multi-task learning and the architectural integration of additional prediction heads.
- Supporting academic and portfolio discussions concerning prospective memory and media interruption.

The model is not intended to provide psychological assessments or individual-level judgements.

## 3. Explicitly Prohibited Uses

The following uses are outside the scope of this research prototype:

- **Clinical and diagnostic applications:** The model must not be used to diagnose cognitive impairment, assess neurological conditions, recommend treatment, or support clinical decisions.
- **Workplace and educational monitoring:** Predictions must not be used to evaluate employee productivity, student ability, attention, or performance.
- **Individual high-stakes decisions:** Model outputs must not determine eligibility, selection, ranking, access to services, or other consequential decisions.
- **Exploratory model deployment:** The Exploratory/concurrent analysis must not be presented as a forecasting system because it includes post-interruption information.
- **Dormant-head interpretation:** Outputs from the resumption and completion heads must not be treated as meaningful predictions. These heads have not been trained using genuine outcome labels.
- **Psychological profiling:** Trait-questionnaire features must not be used to label, screen, or profile identifiable individuals outside an appropriately governed research setting.
- **Unsupported theoretical claims:** The model must not be described as measuring, demonstrating, or proving the Zeigarnik or Ovsiankina effects.

## 4. Training Data

### 4.1 Dataset Source

- **Dataset:** DaRUS — Short-Form Videos Degrade Our Capacity to Retain Intentions: Effect of Context Switching On Prospective Memory.
- **DOI:** `10.18419/DARUS-3327`
- **Licence:** CC BY 4.0.
- **Sample size:** 60 adult participants.
- **Study conditions:** Rest, TikTok, YouTube, and Twitter.
- **Participants per condition:** 15.

The dataset contains prospective-memory and lexical-decision task measurements collected before and after the interruption, together with questionnaire and behavioural measures.

The original study uses specific task stimuli and media-interruption materials. Consequently, the model's findings may be specific to this experimental setting.

### 4.2 Input Features

The primary and secondary prediction tasks use information available before the interruption:

- Assigned interruption condition.
- Pre-interruption behavioural performance.
- Pre-interruption trait-questionnaire measures.
- Relevant pre-interruption computational and cognitive measures.

The feature selection and timing audit are documented in `DATA_DICTIONARY.md` and `outputs/feature_schema.json`.

Post-interruption measurements, derived change scores, and post-interruption engagement ratings are excluded from prospective prediction.

Participant identifiers are used for cross-validation grouping and are not included as predictive features.

### 4.3 Data Limitations

The four shared CSV files do not provide the demographic variables required for subgroup analysis. Consequently, the model's performance across demographic groups is unknown and unaudited.

The dataset is also limited to a single study and experimental setting. It does not provide an independent external validation cohort.

## 5. Model Architecture and Training Status

ICMR-Net uses a shared two-layer neural encoder followed by five task-specific output heads.

| Output head | Target | Status |
|---|---|---|
| PM Accuracy | Post-interruption PM accuracy | Trained |
| PM Reaction Time | Post-interruption PM reaction time | Trained |
| Resumption Probability | Probability of task resumption | Dormant |
| Time to Resumption | Time until task resumption | Dormant |
| Completion Probability | Probability of task completion | Dormant |

### Trained components

The PM accuracy and reaction-time heads are trained using observed dataset outcomes.

### Dormant components

The three resumption-related heads are architecturally implemented but intentionally untrained because the current dataset does not contain corresponding resumption or completion labels.

Their implementation is tested using synthetic tensors to verify architectural behaviour, output structure, and masked-loss properties.

These tests do not establish predictive validity.

Before these heads can be used, they require genuine, ethically collected outcome data, appropriate training objectives, and independent evaluation.

In particular, time-to-resumption modelling must account for censored observations through an appropriate survival-analysis framework. Ordinary regression on observed event times is insufficient.

## 6. Evaluation Protocol

### 6.1 Cross-Validation

The refined evaluation uses participant-grouped repeated five-fold cross-validation.

- Conventional machine-learning baselines: 20 repetitions.
- ICMR-Net: 8 repetitions.
- Participants are assigned to folds as groups to prevent observations from the same participant appearing in both training and evaluation partitions.
- Preprocessing and model selection are performed using training-fold information only.
- Ridge regularisation-strength selection is performed internally within the training data.

A training-fold mean predictor is included as a baseline to establish a minimum performance reference.

### 6.2 Evaluation Metrics

The following regression metrics are reported:

- **Mean Absolute Error (MAE):** Average absolute difference between predicted and observed outcomes.
- **Root Mean Squared Error (RMSE):** Measures prediction error while giving greater weight to larger errors.
- **Coefficient of Determination (R²):** Measures predictive performance relative to the evaluation-set mean baseline.

### 6.3 Interpretation of Intervals

The reported 2.5th–97.5th percentile ranges are calculated across repeated cross-validation results.

These ranges represent **split-sensitivity intervals**, describing how performance varies across sampled fold assignments.

They are not population-level 95% confidence intervals and should not be interpreted as such.

Repeated cross-validation also reuses the same participants. Therefore, these intervals do not establish uncertainty across independently recruited populations.

### 6.4 Model Comparison

The evaluation includes:

- Mean predictor.
- Ridge regression with internal regularisation selection.
- Random Forest.
- XGBoost, where available.
- Support Vector Regression (RBF).
- Small multilayer perceptron.
- ICMR-Net.

Model comparisons should be interpreted cautiously, particularly when models use different repetition counts or non-identical cross-validation partitions.

A definitive assessment of the architecture's additional value requires matched outer folds, identical evaluation participants, and paired comparisons of out-of-fold predictions.

## 7. Previously Recorded Performance

The following values are from the previously documented execution of the refined notebook.

| Model | MAE | Split-sensitivity interval | R² |
|---|---:|---:|---:|
| Random Forest | 0.141 | [0.139, 0.143] | 0.403 |
| ICMR-Net | 0.153 | [0.146, 0.173] | 0.320 |
| XGBoost | 0.154 | [0.149, 0.160] | 0.326 |
| SVR (RBF) | 0.166 | [0.166, 0.166] | 0.285 |
| Ridge | 0.198 | [0.198, 0.198] | -0.968 |
| Mean predictor | 0.237 | [0.237, 0.237] | -0.032 |

These results suggest that Random Forest, XGBoost, and ICMR-Net performed better than the mean-predictor baseline in the recorded experiment.

Ridge regression did not outperform the baseline, demonstrating that additional predictors do not necessarily improve generalisation when the available sample is small.

ICMR-Net achieved performance close to XGBoost and better than Ridge in this execution. However, these results do not independently establish that the neural architecture is superior to conventional models.

The exact results from subsequent executions should be taken from the corresponding generated files in `outputs/metrics/`.

## 8. Known Limitations

### 8.1 Small Sample Size

The dataset contains only 60 participants, with 15 participants per experimental condition.

This limits the statistical power, model stability, and generalisability of the findings.

The number of candidate predictors relative to the available training observations also increases the risk of overfitting.

### 8.2 Limited External Generalisation

The model has been evaluated using one study dataset.

No independent external validation cohort is available in the documented experiment. Performance on different populations, experimental conditions, or task paradigms remains unknown.

### 8.3 Predictive Uncertainty

The repeated-CV intervals reflect sensitivity to fold assignments rather than population-level statistical uncertainty.

Further work is needed to evaluate uncertainty estimation and prediction stability using larger independent datasets.

### 8.4 Demographic Fairness

The shared dataset does not contain sufficient demographic information for meaningful subgroup fairness analysis.

Consequently, differential model performance across demographic groups cannot be assessed.

### 8.5 Statistical Inference

The documented ANCOVA and GEE analyses include multiple condition contrasts.

The previously reported contrasts were not adjusted for multiple comparisons. Their p-values should therefore be interpreted as exploratory.

### 8.6 Dormant Resumption Heads

The resumption and completion heads are architectural components rather than functioning predictive models.

They require genuine outcome labels, suitable loss functions, training, and independent validation.

Time-to-resumption additionally requires survival-analysis methods that account for censoring.

### 8.7 Theoretical Scope

The current experimental design does not manipulate completed versus unfinished tasks and does not measure subsequent task resumption.

Therefore, the findings cannot establish the Zeigarnik or Ovsiankina effects.

## 9. Ethical Considerations

The project uses de-identified research data obtained from the DaRUS repository under its stated CC BY 4.0 licence.

Important ethical considerations include:

- Preserving the original dataset attribution and licence.
- Avoiding attempts to identify individual participants.
- Using trait-questionnaire measures only within the stated research context.
- Avoiding individual-level psychological profiling or consequential decisions.
- Clearly communicating the exploratory nature and limitations of the model.
- Ensuring that any future collection of resumption data follows appropriate ethical review, informed consent, and data-protection procedures.

The project does not redistribute additional personally identifying information.

## 10. Future Development

Potential future research directions include:

1. **Larger participant cohorts:** Replicate the findings using larger and more diverse samples.
2. **External validation:** Evaluate the model on independently collected prospective-memory datasets.
3. **Matched model evaluation:** Compare all model families using identical outer cross-validation partitions.
4. **Uncertainty evaluation:** Investigate calibration, prediction intervals, and stability across independent samples.
5. **Statistical robustness:** Introduce multiplicity-aware inference and prespecified confirmatory analyses.
6. **Resumption data collection:** Conduct a dedicated study with observed task-resumption and completion outcomes.
7. **Survival modelling:** Implement censoring-aware methods for time-to-resumption prediction.
8. **Subgroup evaluation:** Conduct demographic robustness and fairness analyses when suitable data become available.

## 11. Reproducibility and Artefact Provenance

The notebook, `ICMR_Net.ipynb`, is the primary executable research artefact.

A complete execution generates the relevant figures, metrics, predictions, model files, feature metadata, and reproducibility information under `outputs/`.

The repository should preserve the following together:

- Refined research notebook.
- Original dataset provenance and acquisition details.
- Dependency specifications.
- Generated evaluation metrics.
- Out-of-fold prediction files.
- Trained model artefacts.
- Reproducibility configuration.
- Research integrity audit.

Generated results must be associated with the execution that produced them. Metrics, predictions, and model files from different executions should not be mixed.

## 12. Contact and Provenance

For additional methodological details, refer to:

- `README.md`
- `RESEARCH_REPORT.md`
- `DATA_DICTIONARY.md`
- `ICMR_Net_Research_Refined.ipynb`, particularly its Change Log and Research Integrity Audit.

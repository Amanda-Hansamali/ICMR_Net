# ICMR-Net: Interruption-Conditioned Memory and Resumption Network

![ICMR-Net Overview](images/overview.png)

A leakage-audited, participant-grouped machine-learning investigation of
prospective-memory (PM) performance following media interruption. The
repository contains a small multi-task neural research prototype,
conventional machine-learning baselines, statistical analyses,
reproducibility artefacts, and an explicitly dormant resumption
component.


## At a glance

-   **Research question:** Can post-interruption PM accuracy be
    estimated from pre-interruption behavioural performance,
    trait-questionnaire measures, and the assigned interruption
    condition?
-   **Dataset:** DaRUS, DOI
    [10.18419/DARUS-3327](https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi%3A10.18419%2FDARUS-3327),
    distributed under CC BY 4.0. The study dataset contains 60
    participants across four between-subjects conditions: rest, TikTok,
    YouTube, and Twitter (15 participants per condition).
-   **Primary outcome:** Participant-level post-interruption PM
    accuracy.
-   **Secondary outcome:** Post-interruption PM reaction time, analysed
    on the log-seconds scale.
-   **Model:** ICMR-Net, a shared-encoder multi-task neural network with
    trained PM-accuracy and PM-reaction-time heads, plus three
    architecturally implemented but dormant resumption/completion heads.
-   **Evaluation:** Participant-grouped repeated cross-validation. The
    participant identifier is used for grouping and is not a model
    feature.

## Research tasks

  ------------------------------------------------------------------------
  Task                     Permitted inputs        Purpose
  ------------------------ ----------------------- -----------------------
  Primary                  Assigned condition and  Estimate
                           pre-interruption        post-interruption PM
                           behavioural/trait       accuracy
                           features                

  Secondary                The same                Estimate
                           pre-interruption        post-interruption PM
                           feature set             reaction time

  Exploratory/concurrent   May include             Examine concurrent
                           post-interruption       associations; not a
                           measurements            prospective forecast
  ------------------------------------------------------------------------

The notebook explicitly audits post-interruption variables, change
scores, and interruption-engagement ratings. These are excluded from the
Primary and Secondary forecasting feature sets. Exploratory analyses
that use post-interruption information are labelled separately and must
not be described as pre-interruption prediction.

## Results: interpret as a recorded run, not a guarantee

The following values are the results recorded in the previous executed
run and documented in `RESEARCH_REPORT.md`. They are not hard-coded
outputs and are not guaranteed to recur exactly after a fresh execution.

### Primary task: post-interruption PM accuracy

  Model                       MAE   Split-sensitivity interval\*       R²
  ----------------------- ------- ------------------------------ --------
  Random Forest             0.141               \[0.139, 0.143\]    0.403
  ICMR-Net (multi-task)     0.153               \[0.146, 0.173\]    0.320
  XGBoost                   0.154               \[0.149, 0.160\]    0.326
  SVR (RBF)                 0.166               \[0.166, 0.166\]    0.285
  Ridge (tuned)             0.198               \[0.198, 0.198\]   -0.968
  Mean predictor            0.237               \[0.237, 0.237\]   -0.032

*The interval is the 2.5th--97.5th percentile of the metric across
repeated fold assignments. It describes sensitivity to the sampled
cross-validation splits; it is **not** a population-level 95% confidence
interval.*

These results suggest that the tree-based models and ICMR-Net performed
better than the mean-predictor baseline in that run. They do not
establish external validity or reliable performance on new populations.
The small sample and differences in repeat counts/split realisations
also mean that small differences between models should not be
interpreted as a definitive ranking or as an isolated causal effect of
the neural architecture.

The trial-level statistical analyses report a condition-specific
pattern, including a negative pre-to-post interaction for TikTok and a
positive interaction for Twitter relative to rest in the recorded
analysis. These are exploratory findings from 60 participants; the three
condition contrasts were not multiplicity-adjusted. See
`RESEARCH_REPORT.md` for the estimates and caveats.

## Architecture and head status

![ICMR-Net Overview](images/architecture1.png)

The shared two-layer MLP encoder feeds five output heads:

  Head                          Status in this dataset
  ----------------------------- ------------------------------------------------
  PM accuracy                   Trained on observed participant-level labels
  PM reaction time              Trained on observed participant-level labels
  Resumption probability        Dormant: no observed resumption labels
  Time to resumption            Dormant: no observed time-to-resumption labels
  Task completion probability   Dormant: no observed completion labels

The dormant heads are architectural placeholders, not functioning
predictors. Their outputs must not be interpreted. In particular,
time-to-resumption with right-censored observations requires an
appropriate survival-analysis objective and censoring-aware evaluation;
ordinary regression loss on observed times is not sufficient.

## Repository structure

``` text
.
├── ICMR_Net.ipynb
├── README.md
├── RESEARCH_REPORT.md
├── MODEL_CARD.md
├── DATA_DICTIONARY.md
├── requirements.txt
└── outputs/                           # generated by notebook execution
  
```

The exact contents of `outputs/` depend on which notebook cells complete
and which optional dependencies are installed. Some artefacts are
written only after model fitting and evaluation finish. The notebook
also writes `outputs/data_dictionary_inline.json` and a
resumption-schema documentation CSV.

## Installation and execution

### 1. Create an environment and install dependencies

``` bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Provide the dataset

Place the four required DaRUS files in `./data/`:

``` text
data/
├── rt.csv
├── acc.csv
├── q.csv
└── ddm.csv
```

Alternatively, set `ICMR_DATA_DIR` to the directory containing these
files.

The notebook attempts an automatic DaRUS download when files are
missing. Network access, server availability, and archive layout can
affect this step. If the download fails, obtain the files from the DaRUS
record and place them in the expected directory. The notebook
deliberately stops if required inputs remain missing; it does not
substitute synthetic research data.

### 3. Run the refined notebook

Open `ICMR_Net_Research_Refined.ipynb` and execute all cells from top to
bottom.

The notebook creates the `outputs/` directory tree near the beginning of
execution. Figures, metrics, models, predictions, JSON metadata, and
audit artefacts are then written as their respective cells run.
Therefore:

-   A newly created output directory does not mean the analysis
    completed.
-   If execution stops early, some directories may be empty and some
    artefacts may be missing.
-   A complete run requires the real dataset, successful completion of
    all required cells, and the necessary dependencies.
-   SHAP and XGBoost-related figures/analyses may be skipped if optional
    packages are unavailable; the notebook should report that status.

Keep the notebook, data-source details, package versions, and generated
outputs together when archiving a run. Do not mix metrics from one
execution with predictions or model files from another.

## Generated outputs

Typical outputs include:

-   `outputs/figures/`: exploratory plots, model diagnostics,
    architecture diagram, and comparison figures.
-   `outputs/metrics/`: model comparisons, ablations, statistical model
    summaries, permutation importance, and training history.
-   `outputs/predictions/`: participant-level out-of-fold predictions.
-   `outputs/models/`: fitted conventional-model pipeline, ICMR-Net
    weights, and preprocessing objects.
-   `outputs/feature_schema.json`: target, feature, grouping, and model
    metadata.
-   `outputs/reproducibility_config.json`: seed, split settings,
    software versions, and data provenance.
-   `outputs/research_integrity_audit.md`: run-specific
    integrity/readiness summary.

Treat these as generated artefacts. Regenerate them from the notebook
rather than manually editing metric files.

## Data licence and citation

The DaRUS record identifies the dataset as CC BY 4.0. Follow the licence
terms and cite the original dataset/study when reusing it. This
repository does not need to commit the raw CSV files. Verify the current
dataset record and its citation instructions before redistribution.

## Scope, limitations, and responsible use

-   **Small sample:** N=60 (15 per condition) is insufficient for strong
    claims of generalisable predictive performance. Findings and
    split-sensitivity summaries are exploratory.
-   **No external validation:** The reported evaluation is internal
    participant-grouped cross-validation on one study dataset.
-   **No demographic audit:** The shared analysis files do not provide
    the demographic variables needed for subgroup fairness assessment.
-   **No direct resumption outcomes:** The dataset does not contain the
    labels required to train or evaluate resumption/completion heads.
-   **No Zeigarnik/Ovsiankina test:** There is no
    completed-versus-unfinished task manipulation and no measured
    resumption opportunity/behaviour.
-   **No clinical or high-stakes use:** This is a research and portfolio
    prototype, not a validated decision system.

See `MODEL_CARD.md` for intended and prohibited uses, and
`RESEARCH_REPORT.md` for methods, recorded results, and limitations.


## 19. Research Integrity & Readiness Audit

*(Populated automatically from this execution's real outputs.)*

### ✅ Completed, real, executed work
- Leakage-audited Primary task: best model **Random Forest**, MAE=0.1408 [0.1387, 0.1432] vs. mean-predictor floor MAE=0.2374.
- Ablation (Section 12): condition-only=0.1449, behavioural-pre=0.2539, questionnaire-trait=0.2391, combined=0.1979, ICMR-Net(same features)=0.2264.
- Trial-level GEE phase effect (`post`) p=0.1082 (Section 6) -- exact value from this run, not asserted.
- ICMR-Net architecture + masked multi-task loss: 5 unit tests passed on synthetic tensors (Section 8);
  5 validation/leakage tests passed on real data splits (Section 9).
- Secondary RT task executed (Section 13); exploratory concurrent analysis executed and clearly flagged as
  non-predictive (Section 14).

### 🟡 Implemented but intentionally inert
- Resumption-probability, time-to-resumption, and completion-probability heads: real code, real unit tests,
  **zero training on this dataset** (no labels exist). Schema + CSV template shipped (Section 17).

### ❌ Not run / not possible in this environment
- Secondary PsychArchives dataset: not downloaded (network restriction in this sandbox); manual instructions
  provided; no validation claimed.
- Censored survival-style loss for `time_to_resumption`: scoped and described, **not implemented**, since no
  real censored data exists yet to validate it against.

### Strongest defensible portfolio claims
1. A real, leakage-audited pipeline that correctly separates genuine prospective prediction from concurrent
   association -- the single most important methodological fix in this refinement.
2. A small, honestly-scoped multi-task architecture with a masked loss mechanism that is unit-tested to
   provably avoid training on absent labels.
3. Participant-grouped, repeated cross-validation with explicit uncertainty, beating (or not -- reported
   either way) a true floor baseline.

### Remaining limitations (see also Section 16/21)
- N=60 remains small; all intervals above should be read as exploratory, not confirmatory.
- No correction for multiple condition comparisons in the ANCOVA (Section 6) -- flagged, not corrected.
- This dataset still cannot, and does not claim to, test the Zeigarnik or Ovsiankina effects directly.

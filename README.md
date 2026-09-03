# ADHD-200 Dynamic rs-fMRI Classification Pipeline

MATLAB code accompanying:

> Alfawaz, K.M., Balfagih, Z., Almohammedi, A.A., & Balfaqih, M. "Dynamic Resting-state fMRI Features for ADHD Classification Using Hybrid Deep Learning Architectures."

This repository contains the complete pipeline used for preprocessing, feature extraction, model training, evaluation, and confound analysis reported in the manuscript. Raw ADHD-200 imaging data is **not** included (see [Data Availability](#data-availability) below) — this repository contains only the analysis code.

## Requirements

- MATLAB R2021b or later
- [DPARSF](http://rfmri.org/DPARSF) (Data Processing Assistant for Resting-State fMRI), which requires [SPM12](https://www.fil.ion.ucl.ac.uk/spm/software/spm12/)
- MATLAB Deep Learning Toolbox
- MATLAB Statistics and Machine Learning Toolbox
- MATLAB Image Processing Toolbox
- MATLAB Parallel Computing Toolbox (optional, speeds up preprocessing)

## Repository structure

```
preprocessing/        DPARSF configuration, patches, cohort building, motion QC
feature_extraction/   ALFF/fALFF/dALFF/dfALFF computation, sliding-window features
models/                Deep learning architectures (LSTM, TCN, CNN-LSTM, CNN-TCN, standalone CNN)
evaluation/            Statistics toolkit, cross-validation harness, final model evaluation, figures
confound_analysis/     Site, motion, and demographic confound control analyses
utils/                 Demo/orchestration scripts
```

## Pipeline order

The scripts are meant to be run in this order against your own local copy of the ADHD-200 dataset:

### 1. Preprocessing (`preprocessing/`)
- `checkToolboxes.m` — verify required MATLAB toolboxes are licensed and available
- `reorganizeBIDSforDPARSF.m`, `buildFilteredInputFolders.m` — reorganize raw ADHD-200 downloads into DPARSF's expected folder structure
- `buildDPARSFCfg.m` — builds the DPARSF configuration struct (preprocessing steps, motion thresholds, atlas selection)
- `patchDPARSFA_*.m` — four small patches to DPARSF's own `DPARSFA_run.m` fixing bugs encountered during preprocessing (parallel worker handling, a `.DS_Store` file-count bug, a co-registration dialog that blocks headless runs, and an internal `parfor` conflict) — apply these to your local DPARSF installation before running
- `processOneSubjectDPARSF.m`, `runDPARSFPreprocessing.m`, `runDPARSFPreprocessingParallel.m` — run DPARSF preprocessing (slice-timing, realignment, normalization, nuisance regression, smoothing) per subject
- `extractROIsBatch.m`, `resampleAtlasTo3mm.m` — extract ROI-averaged time series using the Schaefer-200 atlas
- `computeMotionAndFinalizeCohort.m` — computes per-subject motion metrics (max translation/rotation, mean framewise displacement) from DPARSF's realignment parameters, applies the motion exclusion threshold (>3mm translation or >3° rotation), and produces the final analyzed cohort
- `buildFinalCohort.m`, `loadRealDPARSFCohort.m`, `phenotypicInspect.m` — cohort assembly and phenotypic data (age, sex, diagnosis) integration
- `diagnoseROIOrdering.m` — diagnostic used to confirm ROI ordering/spatial structure during pipeline validation

### 2. Feature extraction (`feature_extraction/`)
- `DataPipeline.m` — core feature computation: static ALFF/fALFF (whole-scan-duration, whole-brain mALFF-standardized per Zang et al. 2007) and dynamic dALFF/dfALFF (sliding-window, L=30 volumes, step=1, per-subject native scan length), plus data-formatting helpers for each model architecture's expected input shape
- `runFeatureExtraction.m` — orchestrates feature extraction across the full cohort, saves `extracted_features.mat`
- `runWindowSizeRobustness.m` — sensitivity analysis across window lengths L ∈ {15, 30, 45, 60} volumes
- `runDegreeCentralityComparison.m` — computes degree centrality (DC) as an alternative feature, compares against ALFF/fALFF alone and fused

### 3. Models (`models/`)
- `Models.m` — all model architectures: standalone LSTM, standalone TCN, standalone CNN, hybrid CNN-LSTM, hybrid CNN-TCN, and the `trainAndPredict` wrapper used throughout evaluation
- `diagnoseCNNLSTMTraining.m` — diagnostic script used to characterize the hybrid CNN-LSTM/CNN-TCN training instability reported in the manuscript (tests architecture variants, learning rates, regularization, fixed- vs. variable-length sequences)

### 4. Evaluation (`evaluation/`)
- `StatsToolkit.m` — all statistical methods: correct accuracy/sensitivity/specificity/F1/AUC formulas, the 5-fold cross-validation harness (`fixedTestCVHarness`), bootstrap confidence intervals, DeLong AUC confidence intervals/comparison, McNemar test, permutation null test, leave-one-site-out CV, site-only baseline, and the motion/demographics group-difference tests
- `baselineClassifierCheck.m` — early classical-ML sanity check used during pipeline validation
- `runModelTraining.m` — earlier full-model-suite training script (superseded by `runFinalEvaluation.m` once the hybrid architecture instability was characterized)
- `runFinalEvaluation.m` — final, authoritative evaluation of the five reliably-trained models (LSTM, TCN, Linear SVM, Logistic Regression, Random Forest) reported in the manuscript's Table 2/3
- `runStatisticalRigorAnalysis.m` — bootstrap/DeLong confidence intervals, McNemar test, and permutation null test reported in the manuscript
- `runInterpretabilityAnalysis.m`, `rebuildInterpretabilityTables.m` — ROI/network-level interpretability analysis (permutation importance for classical models, occlusion analysis for LSTM/TCN)
- `runSiteOnlyBaseline.m` — the site-membership-only baseline classifier
- `runFigure7_CrossSite.m` — leave-one-site-out cross-validation and the corresponding figure
- `plotFigure6_ROC.m` — ROC curve figure generation

### 5. Confound analysis (`confound_analysis/`)
- `runMotionConfoundControl.m` — confirms the head-motion group difference (Mann-Whitney U) and tests whether classification survives motion-covariate control
- `runDemographicConfoundControl.m` — confirms age/sex group differences and tests whether classification survives sex/age-covariate control

## Notes on reproducibility

- All model evaluation uses a fixed 5-fold cross-validation protocol within the training set, with each fold's model evaluated on the same held-out test set (never used for training, validation, or threshold selection). See `StatsToolkit.fixedTestCVHarness`.
- Decision thresholds are selected via Youden's J statistic on each fold's validation data, never the test set.
- The hybrid CNN-LSTM and CNN-TCN architectures are implemented exactly as specified in the manuscript's Figures 1-2, but were found not to train to a stable, generalizing state at the available sample size — see `models/diagnoseCNNLSTMTraining.m` for the diagnostic evidence, and the manuscript's Discussion for full interpretation. These architectures are included in this repository for transparency and reproducibility, not as recommended production code.

## Data Availability

Raw ADHD-200 imaging and phenotypic data are available from the ADHD-200 Sample repository, part of the International Neuroimaging Data-sharing Initiative (INDI), hosted by NITRC: https://fcon_1000.projects.nitrc.org/indi/adhd200/

This repository does not redistribute any ADHD-200 data.

## License

See [LICENSE](LICENSE).

## Citation

See [CITATION.cff](CITATION.cff).

# Cross-site evaluation of static and dynamic rs-fMRI features for ADHD classification

Code and participant lists for:

> Alfawaz, K.M., Balfagih, Z., Almohammedi, A.A., Balfaqih, M. *Cross-Site Evaluation of Static and Dynamic Resting-State fMRI Features for ADHD Classification Beyond Age, Sex, and Head Motion.* Submitted to *Brain Sciences* (MDPI).

The study measures how much static and dynamic ALFF, fALFF and functional connectivity (FC) add to a baseline of age, sex and head motion when ADHD classifiers are tested at sites they have never seen (645 participants, five ADHD-200 sites, 230 cortical, subcortical and cerebellar regions).

No imaging data are included. The ADHD-200 data are available from the International Neuroimaging Data-sharing Initiative: <https://fcon_1000.projects.nitrc.org/indi/adhd200/>.

## Repository layout

```
setup/           prepare the raw ADHD-200 BIDS download for DPARSF; optional DPARSF patches
preprocessing/   MATLAB preprocessing and 230-region signal extraction (SPM12 + DPABI/DPARSF)
atlas/           230-region whole-brain atlas (MNI 2 mm and the resliced copy used) and labels
data/            eligible participants, analysed sample with exclusion reasons, preprocessing log
analysis/        Python analysis: features, models, bounds, sensitivity analyses, tables
analysis/checks/ numerical checks reported in the article
run_all.sh       the whole Python analysis in the order used for the article
```

## Requirements

- MATLAB (R2021b or later) with SPM12 and DPABI/DPARSF (V5.4 was used)
- Python 3.11 or later with the packages in `requirements.txt` (tested with Python 3.13, NumPy 2.5, SciPy 1.18, pandas 3.0, scikit-learn 1.9, statsmodels 0.15, Matplotlib 3.11)

## 1. Preparing the data (`setup/`)

1. Download the BIDS release of the KKI, NYU, NeuroIMAGE, OHSU and Peking 1–3 cohorts.
2. `reorganizeBIDSforDPARSF.m` copies each participant's functional and T1 images into `FunRaw/<id>/` and `T1Raw/<id>/`.
3. `buildFinalCohort.m` merges the participant tables and keeps participants with a known diagnosis, usable functional and anatomical images and passing quality control. Its output is `data/participants.csv` (678 participants).
4. `buildFilteredInputFolders.m` copies only those participants into a clean input folder.
5. Depending on the DPARSF release, three patches may be needed for unattended runs. Each one backs up `DPARSFA_run.m` before changing it:
   - `patchDPARSFA_DisableInternalParfor.m`
   - `patchDPARSFA_FixParallelWorkersNumberCheck.m`
   - `patchDPARSFA_SuppressCoT1Dialog.m`

## 2. Preprocessing (`preprocessing/`)

```matlab
addpath('preprocessing')
copyfile('atlas/rWholeBrain230.nii', 'D:\ADHD200_proc')
run_preprocessing('D:\ADHD200_proc', 'D:\ADHD200_input', 'data\participants.csv', 'pilot')  % 10 test scans
run_preprocessing('D:\ADHD200_proc', 'D:\ADHD200_input', 'data\participants.csv')           % everyone (resumable)
export_roi_signals('D:\ADHD200_proc', 'data\participants.csv')
```

`run_preprocessing` also accepts `'all', k, n` to run worker *k* of *n* in parallel MATLAB sessions. For each participant it does the following:

- Removes the first four volumes.
- Moves the image origins to the brain centre (`recenter_origin.m`).
- Applies slice-timing correction with the cohort's acquisition order (`slice_timing.m`, cached in `slice_timing_by_cohort.csv`).
- Runs realignment, then unified segmentation with normalisation to MNI space. EPI-template normalisation is a fallback if any region is left without signal.
- Regresses a constant, a linear trend, six realignment parameters and the mean white-matter and CSF signals. A second version also regresses the global signal.
- Extracts the unfiltered mean series of the 230 regions.

`export_roi_signals` writes `roi_signals.mat` and `participants_export.csv`, which are the inputs to the Python analysis. The log of every attempt is in `data/preprocessing_log.csv`; the latest attempt per participant counts.

## 3. Analysis (`analysis/`, `run_all.sh`)

Paths are set by environment variables (`analysis/config.py`):

| Variable | Meaning | Default |
| --- | --- | --- |
| `ADHD_EXPORT` | folder with `roi_signals.mat` and `participants_export.csv` | `export` |
| `ADHD_OUT` | output root (created) | `output` |
| `ADHD_SUBJECTS` | per-participant preprocessing outputs (saved nuisance regressors, used by `motion.py`) | `subjects` |

```bash
pip install -r requirements.txt
ADHD_EXPORT=/path/to/export ADHD_OUT=output ADHD_SUBJECTS=/path/to/subjects ./run_all.sh
```

### Scripts

| Script | What it does |
| --- | --- |
| `build_features.py` | Computes motion (framewise displacement), the motion exclusion and four feature sets for GSR/no GSR and full scan/first 180 s: static mALFF and fALFF, dynamic ALFF summaries, static FC, dynamic FC SD. |
| `loso.py` | Fits the leave-one-site-out baseline (age, sex, mean FD) and two-stage imaging models, computes paired bootstrap differences, and runs the analyses without FD, in boys, and for sex prediction. |
| `posthoc.py` | Analyses from saved predictions: per-site gains, baseline ablation, adjusted association, thresholds, chosen penalties, included vs excluded participants. |
| `bounds_cohorts_regions.py` | Upper bounds, leave-one-cohort-out predictions, cortical vs subcortical/cerebellar regions, regularisation checks, pooled vs held-out-site evaluation and site identification. |
| `bounds_male.py` | Upper bounds in male participants. |
| `wide_grid_fcdfc.py` | Wide penalty grid for static + dynamic FC. |
| `extras.py` | Baseline + dynamic ALFF, random-effects pooling over cohorts, and the correlation of scan duration with dynamic summaries. |
| `new_site.py` | Gain at a new site or cohort: DerSimonian–Laird, REML with modified Hartung–Knapp, and a Bayesian normal–normal model. |
| `extended.py` | Other classifiers, feature representations, nested tuning, window settings, and the analysis in girls. |
| `integration_harmonisation.py` | One-stage and imaging × sex models, within-site standardisation, ComBat. |
| `site_identification.py` | Site identification after harmonisation (inductive) with a permutation null. |
| `harmonisation_pooled.py` | Pooled-CV diagnosis AUC before and after harmonisation. |
| `motion.py` | Complete 24-parameter motion model, censoring, low-motion subsample. |
| `refit_bootstrap.py`, `refit_summary.py` | Full-pipeline refits on bootstrap resamples (model-training uncertainty). |
| `duration_truncation.py` | Dynamic summaries from the first 180, 240, 300 and 360 s of the same scans. |
| `make_tables.py` | Writes all LaTeX table rows, number macros and Figures 2–3 from the result files. |
| `features.py`, `cvtools.py`, `rowspace_lr.py`, `config.py` | Shared code. `rowspace_lr` fits L2 logistic regression exactly in the row space of the training data, so full-pipeline refits are fast. |
| `checks/check_fwl.py` | The two-step 24-parameter cleaning equals one joint regression. |
| `checks/check_nuisance_basis.py` | Rank condition for every participant, recovered vs saved nuisance design, and two-step vs joint regression (`output/GSR/motion/nuisance_check.csv`). |
| `checks/check_rowspace_lr.py` | `rowspace_lr` equals the full fit. |

### Where each result comes from

| Article | Script(s) | Output under `output/GSR/` (unless stated) |
| --- | --- | --- |
| Table 2, Table S2 | `build_features.py`, `posthoc.py` | `features/participants_qc.csv`, `posthoc/included_vs_excluded_*.csv` |
| Table 3, Table S3, Table 13 | `loso.py`, `extras.py` | `results/` in `GSR`, `GSR_180s`, `noGSR` |
| Table 4, Table S6 | `loso.py` | `results/paired_deltas.csv` |
| Table 5 | `bounds_cohorts_regions.py` (margin), `bounds_male.py` | `bounds/margin_sensitivity.csv` |
| Table 6 | `integration_harmonisation.py`, `motion.py` | `integration/`, `harmonisation/`, `motion/` |
| Table 7 | `refit_bootstrap.py`, `refit_summary.py` | `refit/refit_summary.csv` |
| Table 8, Figure 3 | `bounds_cohorts_regions.py` (cohort7, cohort7_180), `extras.py`, `new_site.py` | `bounds/newsite_robust.csv` |
| Tables 9, 12, 15 | `extended.py` | `extended/` |
| Table 10 | `bounds_cohorts_regions.py` (inflate) | `bounds/inflation.csv` |
| Table 11 | `bounds_cohorts_regions.py` (regions) | `bounds/regions_deltas.csv` |
| Table 14, Tables S4, S5, S7 | `posthoc.py` | `posthoc/` |
| Table S8 | `bounds_cohorts_regions.py` (reg), `posthoc.py`, `wide_grid_fcdfc.py` | `bounds/regularisation*.csv`, `posthoc/chosen_C.csv` |
| Table S1 | `preprocessing/slice_timing.m` | `preprocessing/slice_timing_by_cohort.csv` |
| Figure 2 | `make_tables.py` | from `results/` |
| Section 3.4, site identification and pooled CV | `site_identification.py`, `harmonisation_pooled.py` | `harmonisation/` |
| Section 3.6, scan duration | `extras.py`, `duration_truncation.py` | `duration_dynamic.csv`, `duration/` |
| Methods and Appendix A, numerical checks | `checks/` | printed |

Bootstrap seeds are fixed (`SEED = 20261117`). The analyses in the article were run in separate processes, so bootstrap intervals from a single `run_all.sh` run can differ in the third decimal.

## Data files (`data/`)

- `participants.csv`: the 678 eligible participants. Columns: subject_id, site, diagnosis (1 = ADHD), age, sex. This file is the input to preprocessing.
- `sample.csv`: the same participants with cohort, TR, number of volumes, motion summaries, preprocessing outcome, inclusion in the analysed sample (645) and the reason for exclusion.
- `preprocessing_log.csv`: every preprocessing attempt (status, normalisation mode, volumes, TR, origin shifts, run time).

## Atlas (`atlas/`)

230 regions:
- 200 cortical regions from the Schaefer 2018 parcellation (7 networks);
- 16 subcortical regions from the Melbourne Subcortex Atlas (Tian 2020, scale I);
- 14 cerebellar regions from Buckner et al. (2011), 7 networks × 2 hemispheres.

`WholeBrain230_labels.csv` gives each region's structure, name and network. Please cite the original atlases when using these files.

## Citation

See `CITATION.cff`.

## Licence

MIT (see `LICENSE`).

#!/usr/bin/env bash
# Full analysis, in the order used for the article. Paths: see analysis/config.py.
#   ADHD_EXPORT   folder with roi_signals.mat and participants_export.csv (preprocessing/export_roi_signals.m)
#   ADHD_OUT      output root (created)
#   ADHD_SUBJECTS per-participant preprocessing outputs (needed by analysis/motion.py)
set -euo pipefail
: "${ADHD_EXPORT:=export}" "${ADHD_OUT:=output}" "${ADHD_SUBJECTS:=subjects}"
export ADHD_EXPORT ADHD_OUT ADHD_SUBJECTS
A=analysis; O=$ADHD_OUT; G=$O/GSR
PY="python3 -I"

# 1. features (GSR / no GSR, full scan / first 180 s)
$PY $A/build_features.py --export "$ADHD_EXPORT" --out "$O"

# 2. leave-one-site-out models, paired differences, sex prediction
for v in GSR noGSR GSR_180s; do
  F=$O/$v/features
  $PY $A/loso.py --participants $F/participants_qc.csv --static $F/static.csv --dynamic $F/dynamic.csv \
      --fc $F/fc.npz --dfc $F/dfc.npz --out $O/$v/results
done

# 3. analyses from saved predictions
for v in GSR noGSR GSR_180s; do
  $PY $A/posthoc.py --res $O/$v/results --features $O/$v/features --motion $O/motion.csv --out $O/$v/posthoc
done

# 4. upper bounds, leave-one-cohort-out, regions, regularisation, pooled vs held-out site
$PY $A/bounds_cohorts_regions.py --real $G --dur180 $O/GSR_180s/features --out $G/bounds \
    --jobs margin,cohort7,cohort7_180,regions,reg,inflate \
    --extra "first 180 s=$O/GSR_180s/results/oof_main.csv" "no GSR=$O/noGSR/results/oof_main.csv"
$PY $A/bounds_male.py
$PY $A/wide_grid_fcdfc.py
$PY $A/extras.py --out-root "$O"
$PY $A/new_site.py

# 5. classifiers, representations, nested tuning, windows, girls
OMP_NUM_THREADS=1 $PY $A/extended.py --export "$ADHD_EXPORT" --variant GSR --features $G/features --res $G/results \
    --atlas atlas/WholeBrain230_labels.csv --out $G/extended --jobs female,windows,repr,classifiers,nested

# 6. alternative explanations: integration, harmonisation, motion
$PY $A/integration_harmonisation.py --real $G --out $G/integration --jobs joint,interact
$PY $A/integration_harmonisation.py --real $G --out $G/harmonisation --jobs harmon
$PY $A/site_identification.py
$PY $A/harmonisation_pooled.py
$PY $A/motion.py --export "$ADHD_EXPORT" --out-root "$O" --out $G/motion

# 7. model-training uncertainty (slow; two workers can run in parallel)
mkdir -p $G/refit
$PY $A/refit_bootstrap.py 0 100 $G/refit/refit_0.csv
$PY $A/refit_bootstrap.py 1 100 $G/refit/refit_1.csv
$PY $A/refit_summary.py

# 8. scan duration within the same scans
$PY $A/duration_truncation.py

# 9. tables and figures
$PY $A/make_tables.py --out-root "$O" --out paper/tables --fig paper/figures

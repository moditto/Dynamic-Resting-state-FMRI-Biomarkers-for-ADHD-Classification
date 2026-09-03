function runFeatureExtraction(essentialOutputsDir, funRawDir, cohortCSV, outputMatFile, windowLen, step, band, R)
% RUNFEATUREEXTRACTION  Extracts static (ALFF/fALFF) and dynamic
% (dALFF/dfALFF) features for the final, motion-QC'd cohort, using each
% subject's own actual TR (critical for correctness given TR varies by
% site: KKI/OHSU=2.5s, Peking~2.0s, NeuroIMAGE~1.96s).
%
% VARIABLE-LENGTH SEQUENCES (all 5 sites preserved): scan length is
% bimodal across this cohort -- KKI and OHSU use a shorter acquisition
% protocol (~73-74 volumes) than the other three sites (171-258 volumes).
% Rather than truncating everyone to the shortest length (which discarded
% ~58% of the signal for ~76% of the cohort) or excluding KKI/OHSU
% entirely (which would drop 2 of 5 sites, substantially narrowing the
% study's scope relative to the paper's stated 5-site design), each
% subject's dynamic feature sequence is kept at its own NATIVE length.
% Static features (ALFF/fALFF) are computed on each subject's full,
% untruncated time series. Dynamic features are stored as a cell array
% (one cell per subject, variable T_i), which MATLAB's trainNetwork
% supports natively for the sequence-based models (LSTM, TCN, CNN-LSTM,
% CNN-TCN). Only the standalone CNN baseline requires a fixed size
% (imageInputLayer), handled via zero-padding at model-training time --
% see DataPipeline.formatForStandaloneCNN.
%
% Window length (L) and step are in NUMBER OF VOLUMES, applied uniformly
% regardless of TR.
%
% CONFIRMED PARAMETERS FOR YOUR METHODS SECTION (Reviewer #17):
%   Frequency band: 0.01-0.10 Hz
%   Sliding window length L: 30 volumes
%   Step size: 1 volume (fully overlapping)
%   Atlas: Schaefer-200 (Schaefer et al., 2018), 7-network parcellation
%   ALFF standardized per subject (whole-brain mean-normalized, Zang et
%   al. 2007 "mALFF" convention) before use
%
% Inputs:
%   essentialOutputsDir - e.g. 'E:\ADHD200_DPARSF_Final\EssentialOutputs'
%   funRawDir            - e.g. 'E:\ADHD200_DPARSF_Final\FunRaw' (for reading
%                           each subject's real TR from their raw NIfTI header)
%   cohortCSV             - final_cohort_postmotion.csv (filtered internally
%                           to final_included==true)
%   outputMatFile         - where to save extracted features
%   windowLen, step, band, R - defaults: 30, 1, [0.01 0.10], 200
%
% Usage:
%   runFeatureExtraction( ...
%       'E:\ADHD200_DPARSF_Final\EssentialOutputs', ...
%       'E:\ADHD200_DPARSF_Final\FunRaw', ...
%       'E:\ADHD200_DPARSF_Final\final_cohort_postmotion.csv', ...
%       'E:\ADHD200_DPARSF_Final\extracted_features.mat')

    if nargin < 5, windowLen = 30; end
    if nargin < 6, step = 1; end
    if nargin < 7, band = [0.01 0.10]; end
    if nargin < 8, R = 200; end

    % ---- Load final QC'd cohort ----
    cohort = readtable(cohortCSV, 'Delimiter', ',');
    if ismember('final_included', cohort.Properties.VariableNames)
        cohort.final_included = logical(cohort.final_included);
        cohort = cohort(cohort.final_included, :);
    end
    n = height(cohort);
    fprintf('Extracting features for %d subjects in final cohort...\n', n);

    subjectIDs = cohort.subject_id;
    if ~iscell(subjectIDs), subjectIDs = cellstr(string(subjectIDs)); end

    % ---- Load each subject's ROI time series + real TR ----
    tsList = cell(n,1);
    trList = nan(n,1);
    nTimepointsAll = nan(n,1);
    keepMask = true(n,1);

    for i = 1:n
        sid = subjectIDs{i};

        % ROI signals (single-prefix filename, per the fix applied earlier
        % in preprocessing: ROISignals_<sid>.mat, not double-prefixed)
        matPath = fullfile(essentialOutputsDir, sid, ['ROISignals_' sid '.mat']);
        if ~isfile(matPath)
            fprintf('  WARNING: missing ROI signals for %s -- skipping.\n', sid);
            keepMask(i) = false;
            continue
        end
        s = load(matPath);
        if isfield(s, 'ROISignals')
            ts = s.ROISignals;
        else
            fn = fieldnames(s);
            ts = s.(fn{1});
            fprintf('  NOTE: %s -- using field "%s" (ROISignals not found)\n', sid, fn{1});
        end
        if size(ts,2) ~= R
            fprintf('  WARNING: %s has %d ROIs (expected %d) -- skipping.\n', sid, size(ts,2), R);
            keepMask(i) = false;
            continue
        end

        % Real per-subject TR, read from the raw functional NIfTI header
        % (identical method to the one used during preprocessing)
        funcFiles = dir(fullfile(funRawDir, sid, '*.nii*'));
        if isempty(funcFiles)
            fprintf('  WARNING: no raw functional file found for %s to read TR -- skipping.\n', sid);
            keepMask(i) = false;
            continue
        end
        srcFile = fullfile(funcFiles(1).folder, funcFiles(1).name);
        tempUnzipped = '';
        try
            if endsWith(srcFile, '.gz')
                tempDir = tempname; mkdir(tempDir);
                gunzip(srcFile, tempDir);
                [~, gzName] = fileparts(funcFiles(1).name);
                tempUnzipped = fullfile(tempDir, gzName);
                niiInfo = nifti(tempUnzipped);
            else
                niiInfo = nifti(srcFile);
            end
            TR = niiInfo.timing.tspace;
            if ~isempty(tempUnzipped)
                delete(tempUnzipped);
                rmdir(fileparts(tempUnzipped));
            end
        catch ME_tr
            fprintf('  WARNING: could not read TR for %s (%s) -- skipping.\n', sid, ME_tr.message);
            keepMask(i) = false;
            continue
        end

        tsList{i} = ts';   % R x nTimepoints
        trList(i) = TR;
        nTimepointsAll(i) = size(ts,1);
    end

    cohort = cohort(keepMask, :);
    tsList = tsList(keepMask);
    trList = trList(keepMask);
    nTimepointsAll = nTimepointsAll(keepMask);
    n = height(cohort);

    fprintf('Successfully loaded %d subjects.\n', n);
    fprintf('TR range across subjects: %.3f - %.3f s (site-dependent, as expected)\n', min(trList), max(trList));
    fprintf('Scan length range: %d - %d volumes (median %.0f) -- preserved per-subject, no truncation/exclusion.\n', ...
        min(nTimepointsAll), max(nTimepointsAll), median(nTimepointsAll));

    if windowLen > min(nTimepointsAll)
        shortSids = subjectIDs(nTimepointsAll < windowLen);
        error(['windowLen (%d) exceeds %d subjects'' scan length -- these subjects would produce zero ' ...
            'dynamic windows. Either reduce windowLen or exclude these subjects: %s'], ...
            windowLen, numel(shortSids), strjoin(shortSids, ', '));
    end

    % ---- Compute static (ALFF/fALFF) and dynamic (dALFF/dfALFF) features,
    % using EACH SUBJECT'S OWN TR and FULL NATIVE LENGTH (no truncation --
    % variable-length sequences are natively supported by the sequence-based
    % models; only the standalone CNN baseline needs a fixed size, handled
    % separately via zero-padding in DataPipeline.formatForStandaloneCNN) ----
    staticFeats = zeros(n, 2*R);
    dynFeatsCell = cell(n,1);
    T_perSubj = zeros(n,1);

    fprintf('Computing ALFF/fALFF (static) and dALFF/dfALFF (dynamic) features...\n');
    for i = 1:n
        roiTs = tsList{i};
        TR_i = trList(i);

        [a, f] = DataPipeline.computeALFFfALFF(roiTs, TR_i, band);
        staticFeats(i,:) = [a; f]';

        dynFeatsCell{i} = DataPipeline.computeDynamicALFFfALFF(roiTs, TR_i, windowLen, step, band);
        T_perSubj(i) = size(dynFeatsCell{i}, 1);

        if mod(i, 50) == 0
            fprintf('  %d / %d subjects done\n', i, n);
        end
    end

    fprintf('Feature extraction complete. Static: %d x %d. Dynamic: variable-length, T ranges %d - %d windows.\n', ...
        n, 2*R, min(T_perSubj), max(T_perSubj));

    % ---- Save everything needed for model training ----
    save(outputMatFile, 'cohort', 'staticFeats', 'dynFeatsCell', 'trList', 'nTimepointsAll', ...
        'windowLen', 'step', 'band', 'R', 'T_perSubj', '-v7.3');
    fprintf('Saved to: %s\n', outputMatFile);

    % ---- Summary by split/diagnosis, matching your paper's Table 1 format ----
    fprintf('\n=== Final feature-extracted cohort (compare to your Table 1) ===\n');
    for splitName = {'train','test'}
        sp = splitName{1};
        mask = strcmpi(cohort.split, sp);
        adhd = sum(mask & cohort.diagnosis==1);
        td = sum(mask & cohort.diagnosis==0);
        fprintf('%s: ADHD=%d, TD=%d, Total=%d\n', sp, adhd, td, adhd+td);
    end
end

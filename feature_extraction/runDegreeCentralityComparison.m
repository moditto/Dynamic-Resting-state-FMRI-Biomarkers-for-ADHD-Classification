function [dcFeats, resultsTable] = runDegreeCentralityComparison(essentialOutputsDir, cohortCSV, R, nCVFolds)
% RUNDEGREECENTRALITYCOMPARISON  Computes weighted degree centrality (DC)
% per subject from existing ROI time series data (no re-preprocessing
% needed), then evaluates DC alone and DC+ALFF/fALFF fusion via the same
% classical ML pipeline (Linear SVM, Logistic Regression, Random Forest)
% used throughout this revision -- directly addressing the reviewer's
% request to compare ALFF/fALFF against other common rs-fMRI metrics and
% test whether feature fusion helps.
%
% METHOD: weighted degree centrality avoids arbitrary correlation-
% threshold selection (a common source of DC results being sensitive to
% an unprincipled choice). For each subject, the R x R ROI correlation
% matrix is computed from the full (static, unwindowed) time series;
% each ROI's DC = mean of its POSITIVE correlations to all other ROIs
% (negative correlations excluded, standard practice since their
% interpretation as "connectivity strength" is debated).
%
% Usage:
%   [dcFeats, resultsTable] = runDegreeCentralityComparison( ...
%       'E:\ADHD200_DPARSF_Final\EssentialOutputs', ...
%       'E:\ADHD200_DPARSF_Final\final_cohort_postmotion.csv')

    if nargin < 3, R = 200; end
    if nargin < 4, nCVFolds = 5; end

    fprintf('Loading cohort and computing degree centrality from existing ROI time series...\n');
    cohort = readtable(cohortCSV, 'Delimiter', ',');
    if ismember('final_included', cohort.Properties.VariableNames)
        cohort.final_included = logical(cohort.final_included);
        cohort = cohort(cohort.final_included, :);
    end
    n = height(cohort);
    subjectIDs = cohort.subject_id;
    if ~iscell(subjectIDs), subjectIDs = cellstr(string(subjectIDs)); end

    dcFeats = nan(n, R);
    keepMask = true(n,1);
    nanFixCount = 0;

    for i = 1:n
        sid = subjectIDs{i};
        matPath = fullfile(essentialOutputsDir, sid, ['ROISignals_' sid '.mat']);
        if ~isfile(matPath), keepMask(i) = false; continue; end
        s = load(matPath);
        if isfield(s, 'ROISignals')
            ts = s.ROISignals;   % nTimepoints x R
        else
            fn = fieldnames(s); ts = s.(fn{1});
        end
        if size(ts,2) ~= R, keepMask(i) = false; continue; end

        C = corr(ts);                    % R x R correlation matrix
        C(1:R+1:end) = NaN;              % exclude self-correlation from the diagonal
        Cpos = C; Cpos(Cpos < 0) = NaN;  % positive-only, standard convention
        dcRow = mean(Cpos, 2, 'omitnan')';
        % Edge case: if a ROI has NO positive correlations at all for this
        % subject, mean(...,'omitnan') on an all-NaN row returns NaN --
        % replace with 0 (no positive connectivity found) so this doesn't
        % propagate downstream and break classifier training.
        nanFixCount = nanFixCount + sum(isnan(dcRow));
        dcRow(isnan(dcRow)) = 0;
        dcFeats(i,:) = dcRow;

        if mod(i, 100) == 0, fprintf('  %d / %d subjects done\n', i, n); end
    end

    cohort = cohort(keepMask, :);
    dcFeats = dcFeats(keepMask, :);
    n = size(dcFeats, 1);
    fprintf('Computed DC for %d subjects.\n', n);
    if nanFixCount > 0
        fprintf('NOTE: %d DC values (ROI had no positive correlations for that subject) were replaced with 0.\n', nanFixCount);
    end

    % Also load static ALFF/fALFF for the fusion comparison (recomputed
    % here directly from the same ROI time series, so both feature sets
    % are guaranteed to be on the exact same subject set)
    fprintf('Also loading static ALFF/fALFF for the fusion comparison...\n');
    alffFeats = nan(n, 2*R);
    for i = 1:n
        sid = cohort.subject_id{i};
        matPath = fullfile(essentialOutputsDir, sid, ['ROISignals_' sid '.mat']);
        s = load(matPath);
        if isfield(s, 'ROISignals'), ts = s.ROISignals'; else, fn = fieldnames(s); ts = s.(fn{1})'; end
        % Note: TR is needed for ALFF; using a nominal 2.0s here since
        % this comparison is about RELATIVE feature-type performance,
        % not absolute ALFF values -- for the main paper's ALFF results,
        % the real per-subject TR from extracted_features.mat should
        % continue to be used. If exact consistency with the main
        % results is required, merge this script with
        % runFeatureExtraction.m's per-subject TR reading instead.
        [a, f] = DataPipeline.computeALFFfALFF(ts, 2.0, [0.01 0.10]);
        alffFeats(i,:) = [a; f]';
    end

    isTrain = strcmpi(cohort.split, 'train');
    isTest = strcmpi(cohort.split, 'test');
    y = double(cohort.diagnosis);
    yTrain = y(isTrain);
    yTest = y(isTest);

    % Final defensive check: guard against any other unforeseen NaN
    % source before z-scoring/training (should be none at this point,
    % given the fix above, but this prevents a repeat of today's error
    % class regardless of cause).
    if any(isnan(dcFeats(:))), error('Unexpected NaN remains in dcFeats after fix -- investigate before proceeding.'); end
    if any(isnan(alffFeats(:))), error('Unexpected NaN remains in alffFeats -- investigate before proceeding.'); end

    % z-score, train-only stats, for each feature set
    [dcZ, ~, ~] = zscoreTrainOnly(dcFeats, isTrain);
    [alffZ, ~, ~] = zscoreTrainOnly(alffFeats, isTrain);
    fusedFeats = [alffFeats, dcFeats];
    [fusedZ, ~, ~] = zscoreTrainOnly(fusedFeats, isTrain);

    featureSets = struct();
    featureSets.DC_only.X = dcZ;
    featureSets.ALFF_fALFF_only.X = alffZ;
    featureSets.Fused_ALFF_DC.X = fusedZ;

    setNames = fieldnames(featureSets);
    rows = {};
    for fsIdx = 1:numel(setNames)
        fsName = setNames{fsIdx};
        X = featureSets.(fsName).X;
        XTrain = X(isTrain,:); XTest = X(isTest,:);

        for modelType = {'LinearSVM','LogisticRegression','RandomForest'}
            mName = modelType{1};
            fcn = str2func(['fcnDC_' mName]);
            [~, summaryT] = StatsToolkit.fixedTestCVHarness(XTrain, yTrain, XTest, yTest, fcn, nCVFolds);
            meanRow = summaryT('mean', :);
            stdRow = summaryT('std', :);
            fprintf('%s + %s: Acc=%.2f+/-%.2f  AUC=%.4f+/-%.4f\n', fsName, mName, ...
                meanRow.accuracy*100, stdRow.accuracy*100, meanRow.auc, stdRow.auc);
            rows(end+1,:) = {fsName, mName, meanRow.accuracy*100, stdRow.accuracy*100, meanRow.auc, stdRow.auc}; %#ok<AGROW>
        end
    end

    resultsTable = cell2table(rows, 'VariableNames', ...
        {'FeatureSet','Model','Accuracy_mean','Accuracy_std','AUC_mean','AUC_std'});
    disp(resultsTable);
    save('degree_centrality_comparison_results.mat', 'dcFeats', 'resultsTable');
    fprintf('\nSaved to: degree_centrality_comparison_results.mat (in current directory)\n');
end


function [Xz, mu, sigma] = zscoreTrainOnly(X, isTrain)
    mu = mean(X(isTrain,:), 1);
    sigma = std(X(isTrain,:), 0, 1);
    sigma(sigma == 0) = 1;
    Xz = (X - mu) ./ sigma;
end

function [yProb, yProbVal] = fcnDC_LinearSVM(Xtr,ytr,Xval,yval,Xte)
    mdl = fitcsvm(Xtr, ytr, 'KernelFunction', 'linear', 'Standardize', false);
    mdl = fitPosterior(mdl);
    posCol = find(mdl.ClassNames == 1);
    [~, scoreTe] = predict(mdl, Xte);
    yProb = scoreTe(:, posCol);
    if nargout > 1
        [~, scoreVal] = predict(mdl, Xval);
        yProbVal = scoreVal(:, posCol);
    end
end

function [yProb, yProbVal] = fcnDC_LogisticRegression(Xtr,ytr,Xval,yval,Xte)
    mdl = fitclinear(Xtr, ytr, 'Learner', 'logistic');
    posCol = find(mdl.ClassNames == 1);
    [~, scoreTe] = predict(mdl, Xte);
    yProb = scoreTe(:, posCol);
    if nargout > 1
        [~, scoreVal] = predict(mdl, Xval);
        yProbVal = scoreVal(:, posCol);
    end
end

function [yProb, yProbVal] = fcnDC_RandomForest(Xtr,ytr,Xval,yval,Xte)
    mdl = TreeBagger(200, Xtr, ytr, 'Method', 'classification', 'OOBPrediction', 'off');
    posCol = find(str2double(mdl.ClassNames) == 1);
    [~, scoreTe] = predict(mdl, Xte);
    yProb = scoreTe(:, posCol);
    if nargout > 1
        [~, scoreVal] = predict(mdl, Xval);
        yProbVal = scoreVal(:, posCol);
    end
end

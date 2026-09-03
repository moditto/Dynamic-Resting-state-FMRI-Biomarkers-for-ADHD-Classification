function robustnessTable = runWindowSizeRobustness(essentialOutputsDir, funRawDir, cohortCSV, windowSizesToTest, step, band, R, nCVFolds)
% RUNWINDOWSIZEROBUSTNESS  Tests LSTM and TCN performance across several
% sliding-window lengths (L), to demonstrate the robustness/sensitivity
% of the dynamic ALFF/fALFF approach to this parameter choice --
% directly addressing the reviewer request for a window-size sensitivity
% analysis.
%
% Only LSTM and TCN are tested (the dynamic/windowed models); classical
% ML baselines on static features are unaffected by window size and are
% not re-run here.
%
% For each window size, this re-extracts dynamic features from the raw
% ROI time series (window length changes which windows exist, so cannot
% reuse the previously-saved extracted_features.mat) and evaluates via
% the same 5-fold CV protocol used throughout this revision.
%
% Usage:
%   robustnessTable = runWindowSizeRobustness( ...
%       'E:\ADHD200_DPARSF_Final\EssentialOutputs', ...
%       'E:\ADHD200_DPARSF_Final\FunRaw', ...
%       'E:\ADHD200_DPARSF_Final\final_cohort_postmotion.csv', ...
%       [15 30 45 60])
%
% Default windowSizesToTest: [15 30 45 60] (half, the confirmed default,
% 1.5x, and 2x the paper's stated L=30), step=1, band=[0.01 0.10], R=200.

    if nargin < 4, windowSizesToTest = [15 30 45 60]; end
    if nargin < 5, step = 1; end
    if nargin < 6, band = [0.01 0.10]; end
    if nargin < 7, R = 200; end
    if nargin < 8, nCVFolds = 5; end

    % ---- Load cohort and raw ROI time series once (reused across all
    % window sizes tested -- only the windowing step changes) ----
    fprintf('Loading final cohort and raw ROI time series...\n');
    cohort = readtable(cohortCSV, 'Delimiter', ',');
    if ismember('final_included', cohort.Properties.VariableNames)
        cohort.final_included = logical(cohort.final_included);
        cohort = cohort(cohort.final_included, :);
    end
    n = height(cohort);
    subjectIDs = cohort.subject_id;
    if ~iscell(subjectIDs), subjectIDs = cellstr(string(subjectIDs)); end

    tsList = cell(n,1);
    trList = nan(n,1);
    keepMask = true(n,1);

    for i = 1:n
        sid = subjectIDs{i};
        matPath = fullfile(essentialOutputsDir, sid, ['ROISignals_' sid '.mat']);
        if ~isfile(matPath)
            keepMask(i) = false; continue
        end
        s = load(matPath);
        if isfield(s, 'ROISignals')
            ts = s.ROISignals;
        else
            fn = fieldnames(s); ts = s.(fn{1});
        end
        if size(ts,2) ~= R, keepMask(i) = false; continue; end

        funcFiles = dir(fullfile(funRawDir, sid, '*.nii*'));
        if isempty(funcFiles), keepMask(i) = false; continue; end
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
            if ~isempty(tempUnzipped), delete(tempUnzipped); rmdir(fileparts(tempUnzipped)); end
        catch
            keepMask(i) = false; continue
        end

        tsList{i} = ts';   % R x nTimepoints
        trList(i) = TR;
        if mod(i, 100) == 0, fprintf('  %d / %d subjects loaded\n', i, n); end
    end

    cohort = cohort(keepMask, :);
    tsList = tsList(keepMask);
    trList = trList(keepMask);
    n = numel(tsList);
    fprintf('Loaded %d subjects.\n', n);

    isTrain = strcmpi(cohort.split, 'train');
    isTest = strcmpi(cohort.split, 'test');
    y = double(cohort.diagnosis);
    yTrain = y(isTrain);
    yTest = y(isTest);

    minLen = min(cellfun(@(x) size(x,2), tsList));
    validWindows = windowSizesToTest(windowSizesToTest <= minLen);
    if numel(validWindows) < numel(windowSizesToTest)
        fprintf('NOTE: window sizes %s exceed the shortest subject''s scan length (%d) and were skipped.\n', ...
            mat2str(setdiff(windowSizesToTest, validWindows)), minLen);
    end

    rows = {};
    for wl = validWindows
        fprintf('\n========== Window length L = %d ==========\n', wl);

        dynFeatsCell = cell(n,1);
        for i = 1:n
            dynFeatsCell{i} = DataPipeline.computeDynamicALFFfALFF(tsList{i}, trList(i), wl, step, band);
        end
        Tvals = cellfun(@(x) size(x,1), dynFeatsCell);
        fprintf('T (number of windows) range: %d - %d\n', min(Tvals), max(Tvals));

        % z-score, train-only stats
        trainCells = dynFeatsCell(isTrain);
        pooledTrain = cat(1, trainCells{:});
        pooledFlat = reshape(pooledTrain, size(pooledTrain,1), []);
        muFeat = mean(pooledFlat, 1);
        sigmaFeat = std(pooledFlat, 0, 1);
        sigmaFeat(sigmaFeat == 0) = 1;

        dynFeatsZ = cell(size(dynFeatsCell));
        for i = 1:n
            x = dynFeatsCell{i};
            xFlat = reshape(x, size(x,1), []);
            xFlatZ = (xFlat - muFeat) ./ sigmaFeat;
            dynFeatsZ{i} = reshape(xFlatZ, size(x));
        end

        cellFlatSeq = DataPipeline.formatForFlatSequence(dynFeatsZ);
        XTrain = cellFlatSeq(isTrain);
        XTest = cellFlatSeq(isTest);

        for modelType = {'LSTM','TCN'}
            name = modelType{1};
            fcn = str2func(['fcnStandalone' name '_wl']);
            [~, summaryT] = StatsToolkit.fixedTestCVHarness(XTrain, yTrain, XTest, yTest, ...
                @(Xtr,ytr,Xval,yval,Xte) fcn(Xtr,ytr,Xval,yval,Xte,R,[]), nCVFolds);
            meanRow = summaryT('mean', :);
            stdRow = summaryT('std', :);
            fprintf('%s: Acc=%.2f+/-%.2f  AUC=%.4f+/-%.4f\n', name, ...
                meanRow.accuracy*100, stdRow.accuracy*100, meanRow.auc, stdRow.auc);
            rows(end+1, :) = {wl, name, meanRow.accuracy*100, stdRow.accuracy*100, meanRow.auc, stdRow.auc}; %#ok<AGROW>
        end
    end

    robustnessTable = cell2table(rows, 'VariableNames', ...
        {'WindowLength','Model','Accuracy_mean','Accuracy_std','AUC_mean','AUC_std'});
    disp(robustnessTable);
    save('window_size_robustness_results.mat', 'robustnessTable');
    fprintf('\nSaved to: window_size_robustness_results.mat (in current directory)\n');
end


function [yProb, yProbVal] = fcnStandaloneLSTM_wl(Xtr,ytr,Xval,yval,Xte,R,T)
    if nargout > 1
        [yProb, yProbVal] = Models.trainAndPredict(Models.buildStandaloneLSTM(R,T), Xtr,ytr,Xval,yval,Xte);
    else
        yProb = Models.trainAndPredict(Models.buildStandaloneLSTM(R,T), Xtr,ytr,Xval,yval,Xte);
    end
end

function [yProb, yProbVal] = fcnStandaloneTCN_wl(Xtr,ytr,Xval,yval,Xte,R,T)
    if nargout > 1
        [yProb, yProbVal] = Models.trainAndPredict(Models.buildStandaloneTCN(R,T), Xtr,ytr,Xval,yval,Xte);
    else
        yProb = Models.trainAndPredict(Models.buildStandaloneTCN(R,T), Xtr,ytr,Xval,yval,Xte);
    end
end

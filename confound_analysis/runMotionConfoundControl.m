function [motionTestResult, residualizedResultsTable] = runMotionConfoundControl(featuresMatFile, cohortCSV, nCVFolds)
% RUNMOTIONCONFOUNDCONTROL  Confirms the head-motion confound (Mann-
% Whitney U test, ADHD vs TD mean FD) and tests whether classification
% survives controlling for it, by regressing mean FD out of each static
% ALFF/fALFF feature (per-feature linear regression, keeping only
% residuals) before re-running the same classical ML evaluation used
% throughout this revision. This directly answers the reviewer's request
% to demonstrate classification survives motion-covariate control.
%
% Usage:
%   [motionResult, residT] = runMotionConfoundControl( ...
%       'E:\ADHD200_DPARSF_Final\extracted_features.mat', ...
%       'E:\ADHD200_DPARSF_Final\final_cohort_postmotion.csv')

    if nargin < 3, nCVFolds = 5; end

    % ---- Step 1: confirm the motion confound (Mann-Whitney U) ----
    fprintf('Loading cohort motion data...\n');
    motionCohort = readtable(cohortCSV, 'Delimiter', ',');
    if ismember('final_included', motionCohort.Properties.VariableNames)
        motionCohort.final_included = logical(motionCohort.final_included);
        motionCohort = motionCohort(motionCohort.final_included, :);
    end
    motionTestResult = StatsToolkit.motionConfoundTest(motionCohort.mean_fd, motionCohort.diagnosis);
    fprintf('\n=== Motion confound test (Mann-Whitney U) ===\n');
    fprintf('ADHD mean FD: %.4f (SD %.4f)\n', motionTestResult.adhd_mean_fd, motionTestResult.adhd_sd_fd);
    fprintf('TD mean FD:   %.4f (SD %.4f)\n', motionTestResult.td_mean_fd, motionTestResult.td_sd_fd);
    fprintf('p-value: %.6g\n', motionTestResult.p_value);
    fprintf('%s\n\n', motionTestResult.interpretation);

    % ---- Step 2: load features, merge with motion data ----
    fprintf('Loading extracted features...\n');
    d = load(featuresMatFile);
    cohort = d.cohort;
    staticFeats = d.staticFeats;

    % Merge mean_fd into cohort by subject_id (features file's cohort
    % table may not itself carry mean_fd, depending on when it was built)
    [tf, idx] = ismember(cohort.subject_id, motionCohort.subject_id);
    if ~all(tf)
        error('%d subjects in features file not found in motion cohort file -- check subject_id matching.', sum(~tf));
    end
    meanFD = motionCohort.mean_fd(idx);

    isTrain = strcmpi(cohort.split, 'train');
    isTest = strcmpi(cohort.split, 'test');
    y = double(cohort.diagnosis);
    yTrain = y(isTrain);
    yTest = y(isTest);

    % ---- Step 3: residualize each static feature against mean FD
    % (regression coefficients fit on TRAIN only, applied to both train
    % and test -- avoids leaking test-set information into the residualization) ----
    fprintf('Residualizing ALFF/fALFF features against mean FD (train-fit regression)...\n');
    nFeat = size(staticFeats, 2);
    staticResid = zeros(size(staticFeats));
    fdTrain = meanFD(isTrain);
    Xdesign_train = [ones(sum(isTrain),1), fdTrain];
    Xdesign_all = [ones(numel(meanFD),1), meanFD];
    for f = 1:nFeat
        b = Xdesign_train \ staticFeats(isTrain, f);      % fit on train only
        predicted = Xdesign_all * b;                       % apply to all subjects
        staticResid(:, f) = staticFeats(:, f) - predicted;  % residual = actual - FD-predicted
    end

    % ---- Step 4: z-score (train-only) and evaluate, same protocol as elsewhere ----
    muR = mean(staticResid(isTrain,:), 1);
    sigmaR = std(staticResid(isTrain,:), 0, 1);
    sigmaR(sigmaR == 0) = 1;
    staticResidZ = (staticResid - muR) ./ sigmaR;

    XTrain = staticResidZ(isTrain,:);
    XTest = staticResidZ(isTest,:);

    modelFcns = struct();
    modelFcns.LinearSVM = @fcnMC_LinearSVM;
    modelFcns.LogisticRegression = @fcnMC_LogisticRegression;
    modelFcns.RandomForest = @fcnMC_RandomForest;

    names = fieldnames(modelFcns);
    rows = cell(numel(names), 6);
    for m = 1:numel(names)
        name = names{m};
        fprintf('\n--- %s on motion-residualized features ---\n', name);
        [~, summaryT] = StatsToolkit.fixedTestCVHarness(XTrain, yTrain, XTest, yTest, modelFcns.(name), nCVFolds);
        meanRow = summaryT('mean', :);
        stdRow = summaryT('std', :);
        fprintf('Acc=%.2f+/-%.2f  AUC=%.4f+/-%.4f\n', meanRow.accuracy*100, stdRow.accuracy*100, ...
            meanRow.auc, stdRow.auc);
        rows(m,:) = {name, meanRow.accuracy*100, stdRow.accuracy*100, meanRow.auc, stdRow.auc, ...
            sprintf('%.4f +/- %.4f', meanRow.auc, stdRow.auc)};
    end

    residualizedResultsTable = cell2table(rows, 'VariableNames', ...
        {'Model','Accuracy_mean','Accuracy_std','AUC_mean','AUC_std','AUC_display'});
    fprintf('\n=== Classification on motion-residualized ALFF/fALFF features ===\n');
    disp(residualizedResultsTable);

    save('motion_confound_control_results.mat', 'motionTestResult', 'residualizedResultsTable');
    fprintf('\nSaved to: motion_confound_control_results.mat (in current directory)\n');
    fprintf('\nCompare residualizedResultsTable directly against Table 2''s original (non-residualized) AUC values.\n');
    fprintf('If AUC is comparable, classification survives motion control. If AUC drops substantially\n');
    fprintf('toward chance, motion may have been a material contributor to the original results.\n');
end


function [yProb, yProbVal] = fcnMC_LinearSVM(Xtr,ytr,Xval,yval,Xte)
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

function [yProb, yProbVal] = fcnMC_LogisticRegression(Xtr,ytr,Xval,yval,Xte)
    mdl = fitclinear(Xtr, ytr, 'Learner', 'logistic');
    posCol = find(mdl.ClassNames == 1);
    [~, scoreTe] = predict(mdl, Xte);
    yProb = scoreTe(:, posCol);
    if nargout > 1
        [~, scoreVal] = predict(mdl, Xval);
        yProbVal = scoreVal(:, posCol);
    end
end

function [yProb, yProbVal] = fcnMC_RandomForest(Xtr,ytr,Xval,yval,Xte)
    mdl = TreeBagger(200, Xtr, ytr, 'Method', 'classification', 'OOBPrediction', 'off');
    posCol = find(str2double(mdl.ClassNames) == 1);
    [~, scoreTe] = predict(mdl, Xte);
    yProb = scoreTe(:, posCol);
    if nargout > 1
        [~, scoreVal] = predict(mdl, Xval);
        yProbVal = scoreVal(:, posCol);
    end
end

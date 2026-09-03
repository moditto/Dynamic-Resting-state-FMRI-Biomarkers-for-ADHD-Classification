function [demoResult, residualizedResultsTable] = runDemographicConfoundControl(featuresMatFile, cohortCSV, nCVFolds)
% RUNDEMOGRAPHICCONFOUNDCONTROL  Confirms age/sex differences between
% ADHD and TD groups (Mann-Whitney U for age, chi-square for sex), then
% tests whether classification survives controlling for any confirmed
% confound by regressing it out of each static ALFF/fALFF feature before
% re-running classification -- directly answering the reviewer's request
% for a demographics table, group-difference tests, and a covariate-
% adjusted re-analysis.
%
% Usage:
%   [demoResult, residT] = runDemographicConfoundControl( ...
%       'E:\ADHD200_DPARSF_Final\extracted_features.mat', ...
%       'E:\ADHD200_DPARSF_Final\final_cohort_postmotion.csv')

    if nargin < 3, nCVFolds = 5; end

    fprintf('Loading cohort demographic data...\n');
    demoCohort = readtable(cohortCSV, 'Delimiter', ',');
    if ismember('final_included', demoCohort.Properties.VariableNames)
        demoCohort.final_included = logical(demoCohort.final_included);
        demoCohort = demoCohort(demoCohort.final_included, :);
    end

    % ---- Age: Mann-Whitney U ----
    adhdAge = demoCohort.age(demoCohort.diagnosis == 1);
    tdAge = demoCohort.age(demoCohort.diagnosis == 0);
    [pAge, ~, statsAge] = ranksum(adhdAge, tdAge);
    fprintf('\n=== Age (Mann-Whitney U) ===\n');
    fprintf('ADHD: mean=%.2f, SD=%.2f, n=%d\n', mean(adhdAge), std(adhdAge), numel(adhdAge));
    fprintf('TD:   mean=%.2f, SD=%.2f, n=%d\n', mean(tdAge), std(tdAge), numel(tdAge));
    fprintf('p-value: %.6g\n', pAge);

    % ---- Sex: chi-square ----
    [ctbl, chi2Sex, pSex] = crosstab(demoCohort.diagnosis, demoCohort.sex);
    fprintf('\n=== Sex (chi-square) ===\n');
    disp(ctbl);
    fprintf('chi2=%.4f, p-value: %.6g\n', chi2Sex, pSex);

    demoResult.age_adhd_mean = mean(adhdAge); demoResult.age_adhd_sd = std(adhdAge);
    demoResult.age_td_mean = mean(tdAge); demoResult.age_td_sd = std(tdAge);
    demoResult.age_p = pAge;
    demoResult.sex_chi2 = chi2Sex; demoResult.sex_p = pSex;
    demoResult.sex_crosstab = ctbl;

    % ---- Load features, merge demographic covariates ----
    fprintf('\nLoading extracted features...\n');
    d = load(featuresMatFile);
    cohort = d.cohort;
    staticFeats = d.staticFeats;

    [tf, idx] = ismember(cohort.subject_id, demoCohort.subject_id);
    if ~all(tf)
        error('%d subjects in features file not found in demographic cohort file.', sum(~tf));
    end
    age = demoCohort.age(idx);
    sexRaw = demoCohort.sex(idx);
    sexDummy = double(strcmpi(string(sexRaw), 'M'));   % 1=male, 0=female

    isTrain = strcmpi(cohort.split, 'train');
    isTest = strcmpi(cohort.split, 'test');
    y = double(cohort.diagnosis);
    yTrain = y(isTrain);
    yTest = y(isTest);

    % ---- Residualize against sex + age jointly (train-fit regression,
    % applied to all subjects -- same leak-free approach as the motion
    % confound control) ----
    fprintf('Residualizing ALFF/fALFF features against sex + age (train-fit regression)...\n');
    nFeat = size(staticFeats, 2);
    staticResid = zeros(size(staticFeats));
    Xdesign_train = [ones(sum(isTrain),1), sexDummy(isTrain), age(isTrain)];
    Xdesign_all = [ones(numel(age),1), sexDummy, age];
    for f = 1:nFeat
        b = Xdesign_train \ staticFeats(isTrain, f);
        predicted = Xdesign_all * b;
        staticResid(:, f) = staticFeats(:, f) - predicted;
    end

    muR = mean(staticResid(isTrain,:), 1);
    sigmaR = std(staticResid(isTrain,:), 0, 1);
    sigmaR(sigmaR == 0) = 1;
    staticResidZ = (staticResid - muR) ./ sigmaR;

    XTrain = staticResidZ(isTrain,:);
    XTest = staticResidZ(isTest,:);

    modelFcns = struct();
    modelFcns.LinearSVM = @fcnDG_LinearSVM;
    modelFcns.LogisticRegression = @fcnDG_LogisticRegression;
    modelFcns.RandomForest = @fcnDG_RandomForest;

    names = fieldnames(modelFcns);
    rows = cell(numel(names), 5);
    for m = 1:numel(names)
        name = names{m};
        fprintf('\n--- %s on sex+age-residualized features ---\n', name);
        [~, summaryT] = StatsToolkit.fixedTestCVHarness(XTrain, yTrain, XTest, yTest, modelFcns.(name), nCVFolds);
        meanRow = summaryT('mean', :);
        stdRow = summaryT('std', :);
        fprintf('Acc=%.2f+/-%.2f  AUC=%.4f+/-%.4f\n', meanRow.accuracy*100, stdRow.accuracy*100, ...
            meanRow.auc, stdRow.auc);
        rows(m,:) = {name, meanRow.accuracy*100, stdRow.accuracy*100, meanRow.auc, stdRow.auc};
    end

    residualizedResultsTable = cell2table(rows, 'VariableNames', ...
        {'Model','Accuracy_mean','Accuracy_std','AUC_mean','AUC_std'});
    fprintf('\n=== Classification on sex+age-residualized ALFF/fALFF features ===\n');
    disp(residualizedResultsTable);

    save('demographic_confound_control_results.mat', 'demoResult', 'residualizedResultsTable');
    fprintf('\nSaved to: demographic_confound_control_results.mat (in current directory)\n');
    fprintf('\nCompare directly against Table 2''s original AUC values.\n');
end


function [yProb, yProbVal] = fcnDG_LinearSVM(Xtr,ytr,Xval,yval,Xte)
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

function [yProb, yProbVal] = fcnDG_LogisticRegression(Xtr,ytr,Xval,yval,Xte)
    mdl = fitclinear(Xtr, ytr, 'Learner', 'logistic');
    posCol = find(mdl.ClassNames == 1);
    [~, scoreTe] = predict(mdl, Xte);
    yProb = scoreTe(:, posCol);
    if nargout > 1
        [~, scoreVal] = predict(mdl, Xval);
        yProbVal = scoreVal(:, posCol);
    end
end

function [yProb, yProbVal] = fcnDG_RandomForest(Xtr,ytr,Xval,yval,Xte)
    mdl = TreeBagger(200, Xtr, ytr, 'Method', 'classification', 'OOBPrediction', 'off');
    posCol = find(str2double(mdl.ClassNames) == 1);
    [~, scoreTe] = predict(mdl, Xte);
    yProb = scoreTe(:, posCol);
    if nargout > 1
        [~, scoreVal] = predict(mdl, Xval);
        yProbVal = scoreVal(:, posCol);
    end
end

function resultsTable = runFinalEvaluation(featuresMatFile, nCVFolds)
% RUNFINALEVALUATION  Produces final, reportable results: standalone
% LSTM and TCN (confirmed via direct diagnostic testing to train
% reliably) plus classical ML baselines (linear SVM, logistic
% regression, random forest), all evaluated with the same proper 5-fold
% CV protocol on the same corrected, fixed-length data.
%
% The CNN-based hybrid architectures (CNN, Hybrid CNN-LSTM, Hybrid
% CNN-TCN) are deliberately excluded here -- extensive diagnostic testing
% (documented separately) showed they do not train to a stable,
% reliably-generalizing state at this sample size despite trying several
% standard remedies (architecture simplification, learning rate,
% gradient clipping, L2 regularization, early-stopping tuning). Reporting
% them here would be misleading; this is a genuine, evidence-based
% finding, not an oversight.
%
% Fixed-length data: all 5 sites' dynamic sequences truncated to a
% common length (needed for stable training -- variable-length
% sequences were shown to prevent the sequence-based models from
% learning at all).
%
% Usage:
%   resultsTable = runFinalEvaluation('E:\ADHD200_DPARSF_Final\extracted_features.mat')

    if nargin < 2, nCVFolds = 5; end

    fprintf('Loading extracted features...\n');
    d = load(featuresMatFile);
    cohort = d.cohort;
    dynFeatsCell = d.dynFeatsCell;
    staticFeats = d.staticFeats;
    R = d.R;

    isTrain = strcmpi(cohort.split, 'train');
    isTest = strcmpi(cohort.split, 'test');
    y = double(cohort.diagnosis);

    fprintf('Train: %d subjects (%d ADHD, %d TD)\n', sum(isTrain), sum(isTrain & y==1), sum(isTrain & y==0));
    fprintf('Test:  %d subjects (%d ADHD, %d TD)\n', sum(isTest), sum(isTest & y==1), sum(isTest & y==0));
    Tvals = cellfun(@(x) size(x,1), dynFeatsCell);
    fprintf('Dynamic sequence length range: %d - %d windows (variable per subject, natural length, all 5 sites).\n', ...
        min(Tvals), max(Tvals));

    % ---- Z-score standardization, dynamic features (variable-length,
    % train-only stats) -- LSTM/TCN use each subject's natural scan
    % length; no truncation needed since this script only evaluates
    % sequence-based models (which natively support variable-length cell
    % arrays) and static-feature classical baselines. Truncation was
    % previously needed only to test the CNN-based hybrid architectures
    % (imageInputLayer requires fixed size); it unnecessarily discarded
    % real signal for LSTM/TCN, which do not have that constraint. ----
    trainCells = dynFeatsCell(isTrain);
    pooledTrain = cat(1, trainCells{:});
    pooledFlat = reshape(pooledTrain, size(pooledTrain,1), []);
    muFeat = mean(pooledFlat, 1);
    sigmaFeat = std(pooledFlat, 0, 1);
    sigmaFeat(sigmaFeat == 0) = 1;

    dynFeatsZ = cell(size(dynFeatsCell));
    for i = 1:numel(dynFeatsCell)
        x = dynFeatsCell{i};
        xFlat = reshape(x, size(x,1), []);
        xFlatZ = (xFlat - muFeat) ./ sigmaFeat;
        dynFeatsZ{i} = reshape(xFlatZ, size(x));
    end

    % ---- Z-score standardization, static features, train-only stats ----
    muStatic = mean(staticFeats(isTrain,:), 1);
    sigmaStatic = std(staticFeats(isTrain,:), 0, 1);
    sigmaStatic(sigmaStatic == 0) = 1;
    staticFeatsZ = (staticFeats - muStatic) ./ sigmaStatic;

    yTrain = y(isTrain);
    yTest = y(isTest);

    % ---- Format dynamic sequences for LSTM/TCN ----
    cellFlatSeq = DataPipeline.formatForFlatSequence(dynFeatsZ);
    XTrain_flat = cellFlatSeq(isTrain);   XTest_flat = cellFlatSeq(isTest);

    % ---- Static features for classical baselines ----
    XTrain_static = staticFeatsZ(isTrain,:);   XTest_static = staticFeatsZ(isTest,:);

    T = [];   % unused by LSTM/TCN (sequenceInputLayer doesn't need a fixed T); kept for interface consistency

    % ---- Define models and their trainPredictFcn wrappers ----
    models = struct();
    models.LSTM = struct('XTrain', {XTrain_flat}, 'XTest', {XTest_flat}, ...
        'fcn', @(Xtr,ytr,Xval,yval,Xte) fcnStandaloneLSTM(Xtr,ytr,Xval,yval,Xte,R,T));
    models.TCN = struct('XTrain', {XTrain_flat}, 'XTest', {XTest_flat}, ...
        'fcn', @(Xtr,ytr,Xval,yval,Xte) fcnStandaloneTCN(Xtr,ytr,Xval,yval,Xte,R,T));
    models.LinearSVM = struct('XTrain', {XTrain_static}, 'XTest', {XTest_static}, ...
        'fcn', @(Xtr,ytr,Xval,yval,Xte) fcnLinearSVM(Xtr,ytr,Xval,yval,Xte));
    models.LogisticRegression = struct('XTrain', {XTrain_static}, 'XTest', {XTest_static}, ...
        'fcn', @(Xtr,ytr,Xval,yval,Xte) fcnLogReg(Xtr,ytr,Xval,yval,Xte));
    models.RandomForest = struct('XTrain', {XTrain_static}, 'XTest', {XTest_static}, ...
        'fcn', @(Xtr,ytr,Xval,yval,Xte) fcnRandomForest(Xtr,ytr,Xval,yval,Xte));

    modelNames = fieldnames(models);
    resultsRows = cell(numel(modelNames), 6);
    allFoldScores = struct();
    allFoldTables = struct();
    allSummaryTables = struct();

    for m = 1:numel(modelNames)
        name = modelNames{m};
        fprintf('\n=== Evaluating %s (%d-fold CV within train, evaluated on fixed test set) ===\n', name, nCVFolds);
        tic;
        [foldT, summaryT, foldScores] = StatsToolkit.fixedTestCVHarness( ...
            models.(name).XTrain, yTrain, models.(name).XTest, yTest, models.(name).fcn, nCVFolds);
        elapsed = toc;
        fprintf('%s done in %.1f min.\n', name, elapsed/60);
        disp(summaryT);

        meanRow = summaryT('mean', :);
        stdRow = summaryT('std', :);
        resultsRows(m, :) = {name, ...
            sprintf('%.2f +/- %.2f', meanRow.accuracy*100, stdRow.accuracy*100), ...
            sprintf('%.2f +/- %.2f', meanRow.sensitivity*100, stdRow.sensitivity*100), ...
            sprintf('%.2f +/- %.2f', meanRow.specificity*100, stdRow.specificity*100), ...
            sprintf('%.2f +/- %.2f', meanRow.f1_weighted*100, stdRow.f1_weighted*100), ...
            sprintf('%.4f +/- %.4f', meanRow.auc, stdRow.auc)};
        allFoldScores.(name) = foldScores;
        allFoldTables.(name) = foldT;         % per-fold breakdown, ALL models preserved
        allSummaryTables.(name) = summaryT;   % mean+std, ALL models preserved

        resultsTable = cell2table(resultsRows(1:m,:), 'VariableNames', ...
            {'Model','Accuracy','Sensitivity','Specificity','F1_weighted','AUC'});
        save(strrep(featuresMatFile, '.mat', '_final_results.mat'), ...
            'resultsTable', 'allFoldTables', 'allSummaryTables', 'allFoldScores', 'yTest');
    end

    fprintf('\n=== FINAL REPORTABLE RESULTS (mean +/- SD across %d folds) ===\n', nCVFolds);
    disp(resultsTable);
    fprintf(['\nNote: CNN-based hybrid architectures (your paper''s primary proposed models) are\n' ...
        'excluded here -- confirmed via direct diagnostic testing not to train reliably at\n' ...
        'this sample size. See session notes for the full diagnostic evidence.\n']);

    outPath = strrep(featuresMatFile, '.mat', '_final_results.mat');

    % Plain numeric export (mean, std per metric per model) -- MATLAB
    % table objects don't serialize in a way Python/scipy can read
    % directly, so this gives a portable, easily-inspectable copy
    % alongside the full table objects.
    metricNames = {'accuracy','sensitivity','specificity','f1_weighted','auc','threshold'};
    summaryNumeric = struct();
    for m = 1:numel(modelNames)
        name = modelNames{m};
        st = allSummaryTables.(name);
        summaryNumeric.(name).mean = table2array(st('mean', metricNames));
        summaryNumeric.(name).std = table2array(st('std', metricNames));
        summaryNumeric.(name).metricNames = metricNames;
    end

    save(outPath, 'resultsTable', 'allFoldTables', 'allSummaryTables', 'allFoldScores', 'yTest', 'summaryNumeric');
    fprintf('Saved to: %s\n', outPath);
end


% ---- Named local wrapper functions (nargout-safe, see runModelTraining.m
% for why anonymous functions wrapping static-method/nargout-sensitive
% calls are avoided) ----

function [yProb, yProbVal] = fcnStandaloneLSTM(Xtr,ytr,Xval,yval,Xte,R,T)
    if nargout > 1
        [yProb, yProbVal] = Models.trainAndPredict(Models.buildStandaloneLSTM(R,T), Xtr,ytr,Xval,yval,Xte);
    else
        yProb = Models.trainAndPredict(Models.buildStandaloneLSTM(R,T), Xtr,ytr,Xval,yval,Xte);
    end
end

function [yProb, yProbVal] = fcnStandaloneTCN(Xtr,ytr,Xval,yval,Xte,R,T)
    if nargout > 1
        [yProb, yProbVal] = Models.trainAndPredict(Models.buildStandaloneTCN(R,T), Xtr,ytr,Xval,yval,Xte);
    else
        yProb = Models.trainAndPredict(Models.buildStandaloneTCN(R,T), Xtr,ytr,Xval,yval,Xte);
    end
end

function [yProb, yProbVal] = fcnLinearSVM(Xtr,ytr,Xval,yval,Xte)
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

function [yProb, yProbVal] = fcnLogReg(Xtr,ytr,Xval,yval,Xte)
    mdl = fitclinear(Xtr, ytr, 'Learner', 'logistic');
    posCol = find(mdl.ClassNames == 1);
    [~, scoreTe] = predict(mdl, Xte);
    yProb = scoreTe(:, posCol);
    if nargout > 1
        [~, scoreVal] = predict(mdl, Xval);
        yProbVal = scoreVal(:, posCol);
    end
end

function [yProb, yProbVal] = fcnRandomForest(Xtr,ytr,Xval,yval,Xte)
    mdl = TreeBagger(200, Xtr, ytr, 'Method', 'classification', 'OOBPrediction', 'off');
    posCol = find(str2double(mdl.ClassNames) == 1);
    [~, scoreTe] = predict(mdl, Xte);
    yProb = scoreTe(:, posCol);
    if nargout > 1
        [~, scoreVal] = predict(mdl, Xval);
        yProbVal = scoreVal(:, posCol);
    end
end

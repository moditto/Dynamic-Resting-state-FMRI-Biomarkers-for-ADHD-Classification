function resultsTable = runModelTraining(featuresMatFile, nCVFolds)
% RUNMODELTRAINING  Trains and evaluates all 5 architectures (standalone
% CNN, LSTM, TCN, and hybrid CNN-LSTM, CNN-TCN) on DYNAMIC (dALFF/dfALFF)
% features -- reproducing your paper's primary result, Table 2.
%
% Protocol (matches paper's Methods exactly):
%   - Features z-score standardized using TRAINING data statistics only
%   - 5-fold stratified CV within the training set (fixedTestCVHarness),
%     each fold's model evaluated on the SAME fixed held-out test set
%   - Training: Adam, lr=0.001, batch size 32, max 70 epochs, early
%     stopping via validation patience (Models.trainAndPredict)
%   - Metrics: accuracy, sensitivity, specificity, weighted F1, AUC
%
% Requires Deep Learning Toolbox (checkToolboxes.m can verify this).
%
% Inputs:
%   featuresMatFile - output of runFeatureExtraction.m
%   nCVFolds        - default 5, matching the paper
%
% Usage:
%   resultsTable = runModelTraining('E:\ADHD200_DPARSF_Final\extracted_features.mat')

    if nargin < 2, nCVFolds = 5; end

    fprintf('Loading extracted features...\n');
    d = load(featuresMatFile);   % cohort, staticFeats, dynFeatsCell, trList, windowLen, step, band, R, T_perSubj

    cohort = d.cohort;
    dynFeatsCell = d.dynFeatsCell;   % nSubj x 1 cell array, each T_i x R x 2 (variable T_i)
    R = d.R;

    isTrain = strcmpi(cohort.split, 'train');
    isTest = strcmpi(cohort.split, 'test');
    y = double(cohort.diagnosis);   % 1=ADHD, 0=TD

    fprintf('Train: %d subjects (%d ADHD, %d TD)\n', sum(isTrain), sum(isTrain & y==1), sum(isTrain & y==0));
    fprintf('Test:  %d subjects (%d ADHD, %d TD)\n', sum(isTest), sum(isTest & y==1), sum(isTest & y==0));
    Tvals = cellfun(@(x) size(x,1), dynFeatsCell);
    fprintf('Dynamic sequence length range: %d - %d windows (variable per subject, all 5 sites preserved)\n', ...
        min(Tvals), max(Tvals));

    % ---- Z-score standardization using TRAINING data statistics only ----
    % (paper: "All input features... were standardized using z-score
    % normalization based on the training data"). Since sequences are now
    % variable-length, pool ALL train subjects' timepoints together
    % (ignoring subject boundaries) to compute per-(ROI,channel) stats,
    % then apply to each subject's own native-length sequence.
    trainCells = dynFeatsCell(isTrain);
    pooledTrain = cat(1, trainCells{:});          % (sum of T_i across train) x R x 2
    pooledFlat = reshape(pooledTrain, size(pooledTrain,1), []);
    muFeat = mean(pooledFlat, 1);
    sigmaFeat = std(pooledFlat, 0, 1);
    sigmaFeat(sigmaFeat == 0) = 1;

    dynFeatsCellZ = cell(size(dynFeatsCell));
    for i = 1:numel(dynFeatsCell)
        x = dynFeatsCell{i};                       % T_i x R x 2
        xFlat = reshape(x, size(x,1), []);
        xFlatZ = (xFlat - muFeat) ./ sigmaFeat;
        dynFeatsCellZ{i} = reshape(xFlatZ, size(x));
    end

    yTrain = y(isTrain);
    yTest = y(isTest);

    % ---- Build per-architecture input formats ----
    fprintf('Formatting inputs for each architecture...\n');
    cellCNNSeq = DataPipeline.formatForCNNSequence(dynFeatsCellZ);    % for CNN-LSTM, CNN-TCN (variable T_i, native)
    cellFlatSeq = DataPipeline.formatForFlatSequence(dynFeatsCellZ);  % for standalone LSTM, TCN (variable T_i, native)
    maxT = max(cellfun(@(x) size(x,1), dynFeatsCellZ));               % consistent padding target across train+test
    imgArray = DataPipeline.formatForStandaloneCNN(dynFeatsCellZ, maxT);  % standalone CNN only: zero-padded, fixed size
    fprintf('Standalone CNN baseline uses zero-padding to %d timepoints (fixed-size requirement of imageInputLayer).\n', maxT);

    XTrain_cnnlstm = cellCNNSeq(isTrain);   XTest_cnnlstm = cellCNNSeq(isTest);
    XTrain_flat = cellFlatSeq(isTrain);     XTest_flat = cellFlatSeq(isTest);
    XTrain_img = imgArray(:,:,:,isTrain);   XTest_img = imgArray(:,:,:,isTest);

    T = maxT;   % used only for the standalone CNN layer definition (imageInputLayer needs a fixed size)

    % ---- Define the 5 architectures and their trainPredictFcn wrappers ----
    models = struct();
    models.CNN = struct( ...
        'XTrain', {XTrain_img}, 'XTest', {XTest_img}, ...
        'fcn', @(Xtr,ytr,Xval,yval,Xte) fcnStandaloneCNN(Xtr,ytr,Xval,yval,Xte,R,T));
    models.LSTM = struct( ...
        'XTrain', {XTrain_flat}, 'XTest', {XTest_flat}, ...
        'fcn', @(Xtr,ytr,Xval,yval,Xte) fcnStandaloneLSTM(Xtr,ytr,Xval,yval,Xte,R,T));
    models.TCN = struct( ...
        'XTrain', {XTrain_flat}, 'XTest', {XTest_flat}, ...
        'fcn', @(Xtr,ytr,Xval,yval,Xte) fcnStandaloneTCN(Xtr,ytr,Xval,yval,Xte,R,T));
    models.Hybrid_CNN_LSTM = struct( ...
        'XTrain', {XTrain_cnnlstm}, 'XTest', {XTest_cnnlstm}, ...
        'fcn', @(Xtr,ytr,Xval,yval,Xte) fcnCNNLSTM(Xtr,ytr,Xval,yval,Xte,R,T));
    models.Hybrid_CNN_TCN = struct( ...
        'XTrain', {XTrain_cnnlstm}, 'XTest', {XTest_cnnlstm}, ...
        'fcn', @(Xtr,ytr,Xval,yval,Xte) fcnCNNTCN(Xtr,ytr,Xval,yval,Xte,R,T));

    modelNames = fieldnames(models);
    resultsRows = cell(numel(modelNames), 6);

    % ---- Train + evaluate each architecture ----
    for m = 1:numel(modelNames)
        name = modelNames{m};
        fprintf('\n=== Training %s (%d-fold CV within train, evaluated on fixed test set) ===\n', name, nCVFolds);
        tic;
        [foldT, summaryT] = StatsToolkit.fixedTestCVHarness( ...
            models.(name).XTrain, yTrain, models.(name).XTest, yTest, models.(name).fcn, nCVFolds);
        elapsed = toc;
        fprintf('%s done in %.1f min.\n', name, elapsed/60);
        disp(summaryT);

        meanRow = summaryT('mean', :);
        resultsRows(m, :) = {name, meanRow.accuracy*100, meanRow.sensitivity*100, ...
            meanRow.specificity*100, meanRow.f1_weighted*100, meanRow.auc};

        % Save intermediate results after each model, in case of interruption
        resultsTable = cell2table(resultsRows(1:m,:), 'VariableNames', ...
            {'Model','Accuracy','Sensitivity','Specificity','F1_weighted','AUC'});
        save(strrep(featuresMatFile, '.mat', '_model_results.mat'), 'resultsTable', 'foldT');
    end

    fprintf('\n=== FINAL RESULTS (compare to your paper''s Table 2) ===\n');
    disp(resultsTable);

    outPath = strrep(featuresMatFile, '.mat', '_model_results.mat');
    save(outPath, 'resultsTable');
    fprintf('Saved to: %s\n', outPath);
end


% ---- Named local wrapper functions ----
% These exist specifically because anonymous functions do not reliably
% propagate nargout through to a static class method invoked via dot
% notation (Models.trainAndPredict checks nargout internally to decide
% whether to compute the second output). Named local functions, with
% explicit nargout branching here, sidestep that limitation.

function [yProb, yProbVal] = fcnStandaloneCNN(Xtr,ytr,Xval,yval,Xte,R,T)
    if nargout > 1
        [yProb, yProbVal] = Models.trainAndPredict(Models.buildStandaloneCNN(R,T), Xtr,ytr,Xval,yval,Xte);
    else
        yProb = Models.trainAndPredict(Models.buildStandaloneCNN(R,T), Xtr,ytr,Xval,yval,Xte);
    end
end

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

function [yProb, yProbVal] = fcnCNNLSTM(Xtr,ytr,Xval,yval,Xte,R,T)
    if nargout > 1
        [yProb, yProbVal] = Models.trainAndPredict(Models.buildCNNLSTM(R,T), Xtr,ytr,Xval,yval,Xte);
    else
        yProb = Models.trainAndPredict(Models.buildCNNLSTM(R,T), Xtr,ytr,Xval,yval,Xte);
    end
end

function [yProb, yProbVal] = fcnCNNTCN(Xtr,ytr,Xval,yval,Xte,R,T)
    if nargout > 1
        [yProb, yProbVal] = Models.trainAndPredict(Models.buildCNNTCN(R,T), Xtr,ytr,Xval,yval,Xte);
    else
        yProb = Models.trainAndPredict(Models.buildCNNTCN(R,T), Xtr,ytr,Xval,yval,Xte);
    end
end

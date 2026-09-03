function [roiImportanceTable, networkImportanceTable] = runInterpretabilityAnalysis( ...
    featuresMatFile, schaeferLabelsCSV, nPermutations)
% RUNINTERPRETABILITYANALYSIS  Computes per-ROI importance for each of
% the 5 final, reliably-trained models (LSTM, TCN, Linear SVM, Logistic
% Regression, Random Forest), then aggregates to Schaefer-200 network
% level, directly addressing the reviewer's request for an
% interpretability analysis tied to the chosen atlas.
%
% METHOD (documented explicitly per model class -- see Methods text):
%   - Classical models (Linear SVM, Logistic Regression, Random Forest):
%     standard PERMUTATION IMPORTANCE. Each ROI's ALFF+fALFF values are
%     shuffled together (jointly, preserving their pairing) across test
%     subjects; importance = drop in test AUC relative to the unpermuted
%     baseline, averaged over nPermutations repeats for stability.
%   - Sequence models (LSTM, TCN): OCCLUSION ANALYSIS (zeroing), the
%     standard interpretability approach for deep sequence models where
%     permutation is less well-defined for variable-length input. Each
%     ROI's dALFF/dfALFF channels are set to zero across the full time
%     series for all test subjects; importance = drop in test AUC
%     relative to the unoccluded baseline.
%
% Each model is retrained ONCE on the full training set (not per-CV-fold),
% matching the paper's own stated "retrain on full training cohort"
% protocol -- this gives one final, interpretable model per architecture
% rather than needing to aggregate importance across 5 fold-models.
%
% schaeferLabelsCSV: path to the official CBIG Schaefer2018 200-parcel
%   7-network centroid/label file (download instructions given
%   separately). Must have a "ROI Name" column formatted like
%   "7Networks_LH_Vis_1", "7Networks_RH_Default_PCC_1", etc. -- the
%   network name is parsed from this string.
%
% Usage:
%   [roiT, netT] = runInterpretabilityAnalysis( ...
%       'E:\ADHD200_DPARSF_Final\extracted_features.mat', ...
%       'C:\ADHD Project\Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.Centroid_RAS.csv')

    if nargin < 3, nPermutations = 20; end

    fprintf('Loading features and Schaefer-200 labels...\n');
    d = load(featuresMatFile);
    cohort = d.cohort;
    dynFeatsCell = d.dynFeatsCell;
    staticFeats = d.staticFeats;
    R = d.R;

    labelsT = readtable(schaeferLabelsCSV);
    roiNameCol = labelsT.Properties.VariableNames{contains(lower(labelsT.Properties.VariableNames), 'roi') & ...
        contains(lower(labelsT.Properties.VariableNames), 'name')};
    if isempty(roiNameCol)
        error('Could not find a "ROI Name" column in %s -- check the file/column naming.', schaeferLabelsCSV);
    end
    roiNames = labelsT.(roiNameCol);
    if ~iscell(roiNames), roiNames = cellstr(string(roiNames)); end
    if numel(roiNames) ~= R
        error('Labels file has %d ROIs, but features have R=%d -- check these match (same parcel count/ordering).', ...
            numel(roiNames), R);
    end

    networkNames = cell(R,1);
    for i = 1:R
        parts = strsplit(roiNames{i}, '_');
        % Format: 7Networks_LH_Vis_1  ->  parts = {'7Networks','LH','Vis','1'}
        if numel(parts) >= 3
            networkNames{i} = parts{3};
        else
            networkNames{i} = 'Unknown';
        end
    end
    fprintf('Networks found: %s\n', strjoin(unique(networkNames), ', '));

    isTrain = strcmpi(cohort.split, 'train');
    isTest = strcmpi(cohort.split, 'test');
    y = double(cohort.diagnosis);
    yTrain = y(isTrain);
    yTest = y(isTest);

    % ---- Static features: z-score (train-only), split train into
    % train/val for models that need it ----
    muStatic = mean(staticFeats(isTrain,:), 1);
    sigmaStatic = std(staticFeats(isTrain,:), 0, 1);
    sigmaStatic(sigmaStatic == 0) = 1;
    staticFeatsZ = (staticFeats - muStatic) ./ sigmaStatic;
    XTrainStatic = staticFeatsZ(isTrain,:);
    XTestStatic = staticFeatsZ(isTest,:);

    % ---- Dynamic features: z-score (train-only, pooled across variable T) ----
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
    cellFlatSeq = DataPipeline.formatForFlatSequence(dynFeatsZ);
    XTrainSeq = cellFlatSeq(isTrain);
    XTestSeq = cellFlatSeq(isTest);

    roiImportance = struct();

    % ==================== Classical models: permutation importance ====================
    classicalModels = struct();
    classicalModels.LinearSVM.trainFcn = @(X,yy) fitPosterior(fitcsvm(X, yy, 'KernelFunction', 'linear', 'Standardize', false));
    classicalModels.LogisticRegression.trainFcn = @(X,yy) fitclinear(X, yy, 'Learner', 'logistic');
    classicalModels.RandomForest.trainFcn = @(X,yy) TreeBagger(200, X, yy, 'Method', 'classification', 'OOBPrediction', 'off');

    classicalNames = fieldnames(classicalModels);
    for c = 1:numel(classicalNames)
        name = classicalNames{c};
        fprintf('\n--- %s: permutation importance ---\n', name);
        mdl = classicalModels.(name).trainFcn(XTrainStatic, yTrain);
        [baselineAUC, scoreFcn] = evalStaticModel(mdl, XTestStatic, yTest, name);
        fprintf('Baseline test AUC: %.4f\n', baselineAUC);

        importance = zeros(R,1);
        for r = 1:R
            cols = [r, R+r];   % ALFF and fALFF columns for this ROI
            drops = zeros(nPermutations,1);
            for p = 1:nPermutations
                Xperm = XTestStatic;
                permIdx = randperm(size(Xperm,1));
                Xperm(:, cols) = Xperm(permIdx, cols);
                permAUC = scoreFcn(Xperm);
                drops(p) = baselineAUC - permAUC;
            end
            importance(r) = mean(drops);
            if mod(r, 50) == 0, fprintf('  ROI %d/%d done\n', r, R); end
        end
        roiImportance.(name) = importance;
    end

    % ==================== Sequence models: occlusion analysis ====================
    seqModels = {'LSTM','TCN'};
    for s = 1:numel(seqModels)
        name = seqModels{s};
        fprintf('\n--- %s: occlusion analysis ---\n', name);

        % Hold out 20% of train as validation for early stopping (single
        % final model, matching the paper's stated retrain-on-full-train protocol)
        cvHold = cvpartition(yTrain, 'HoldOut', 0.2, 'Stratify', true);
        Xtr = XTrainSeq(training(cvHold)); ytr = categorical(yTrain(training(cvHold)));
        Xval = XTrainSeq(test(cvHold)); yval = categorical(yTrain(test(cvHold)));

        if strcmp(name, 'LSTM')
            net = trainNetwork(Xtr, ytr, Models.buildStandaloneLSTM(R, []), ...
                trainingOptions('adam', 'InitialLearnRate', 0.001, 'MaxEpochs', 70, 'MiniBatchSize', 32, ...
                'ValidationData', {Xval, yval}, 'ValidationPatience', 10, 'Shuffle', 'every-epoch', 'Verbose', false));
        else
            net = trainNetwork(Xtr, ytr, Models.buildStandaloneTCN(R, []), ...
                trainingOptions('adam', 'InitialLearnRate', 0.001, 'MaxEpochs', 70, 'MiniBatchSize', 32, ...
                'ValidationData', {Xval, yval}, 'ValidationPatience', 10, 'Shuffle', 'every-epoch', 'Verbose', false));
        end

        baselineAUC = evalSeqModel(net, XTestSeq, yTest);
        fprintf('Baseline test AUC: %.4f\n', baselineAUC);

        importance = zeros(R,1);
        for r = 1:R
            XOccluded = cell(size(XTestSeq));
            rowsToZero = [r, R+r];   % dALFF and dfALFF rows for this ROI (2R x T format)
            for i = 1:numel(XTestSeq)
                xo = XTestSeq{i};
                xo(rowsToZero, :) = 0;
                XOccluded{i} = xo;
            end
            occAUC = evalSeqModel(net, XOccluded, yTest);
            importance(r) = baselineAUC - occAUC;
            if mod(r, 50) == 0, fprintf('  ROI %d/%d done\n', r, R); end
        end
        roiImportance.(name) = importance;
    end

    % Defensive save of the raw importance values BEFORE any table
    % formatting -- this is the expensive part (5 models trained, 1000
    % ROI evaluations); if table construction below has a bug, the
    % underlying computation should never be lost to a re-run.
    save(strrep(featuresMatFile, '.mat', '_interpretability_raw.mat'), 'roiImportance', 'roiNames', 'networkNames');
    fprintf('Raw importance values saved (safety checkpoint): %s\n', ...
        strrep(featuresMatFile, '.mat', '_interpretability_raw.mat'));

    % ==================== Aggregate and report ====================
    modelNames = [classicalNames; seqModels'];
    roiRows = cell(R, numel(modelNames)+2);
    for r = 1:R
        importanceRow = num2cell(cellfun(@(m) roiImportance.(m)(r), modelNames))';   % transpose to row
        roiRows(r,:) = [{roiNames{r}}, {networkNames{r}}, importanceRow];
    end
    roiImportanceTable = cell2table(roiRows, 'VariableNames', [{'ROI','Network'}, modelNames(:)']);

    networks = unique(networkNames);
    netRows = cell(numel(networks), numel(modelNames)+1);
    for n = 1:numel(networks)
        mask = strcmp(networkNames, networks{n});
        importanceRow = num2cell(cellfun(@(m) mean(roiImportance.(m)(mask)), modelNames))';   % transpose to row
        netRows(n,:) = [{networks{n}}, importanceRow];
    end
    networkImportanceTable = cell2table(netRows, 'VariableNames', [{'Network'}, modelNames(:)']);

    fprintf('\n=== Network-level importance (mean AUC drop when occluded/permuted) ===\n');
    disp(networkImportanceTable);

    save(strrep(featuresMatFile, '.mat', '_interpretability.mat'), 'roiImportanceTable', 'networkImportanceTable');
    fprintf('\nSaved to: %s\n', strrep(featuresMatFile, '.mat', '_interpretability.mat'));
end


function [baselineAUC, scoreFcn] = evalStaticModel(mdl, XTest, yTest, modelName)
    if strcmp(modelName, 'RandomForest')
        posCol = find(str2double(mdl.ClassNames) == 1);
        [~, scoreTe] = predict(mdl, XTest);
    else
        posCol = find(mdl.ClassNames == 1);
        [~, scoreTe] = predict(mdl, XTest);
    end
    [~,~,~,baselineAUC] = perfcurve(yTest, scoreTe(:,posCol), 1);
    scoreFcn = @(Xp) computeAUCForX(mdl, Xp, yTest, posCol);
end

function auc = computeAUCForX(mdl, X, yTest, posCol)
    [~, sc] = predict(mdl, X);
    [~,~,~,auc] = perfcurve(yTest, sc(:,posCol), 1);
end

function auc = evalSeqModel(net, XTest, yTest)
    scores = predict(net, XTest);
    classNames = net.Layers(end).Classes;
    posCol = find(classNames == categorical(1));
    [~,~,~,auc] = perfcurve(yTest, scores(:,posCol), 1);
end

function diagnoseCNNLSTMTraining(featuresMatFile, lr, gradClip, useSimplified, forceFixedLength, l2reg, valPatience)
% DIAGNOSECNNLSTMTRAINING  Trains the Hybrid CNN-LSTM model on a single
% 80/20 train/validation split (not full CV), with verbose output and a
% live training-progress plot.
%
% lr: initial learning rate (default 0.001)
% gradClip: gradient threshold for clipping (default Inf = no clipping)
% useSimplified: if true, uses the reduced-capacity architecture variant
% forceFixedLength: if true, truncates ALL subjects (all 5 sites) to a
%     common length -- confirmed necessary for normal training
% l2reg: L2 weight regularization strength (default 0)
% valPatience: number of validation checks with no improvement before
%     stopping (default 10, checked every 10 iterations = 100 iterations
%     of patience). A run with l2reg=1e-2 showed validation accuracy
%     peak at 68.6% around iteration 110, then overfit badly by the time
%     training finally stopped ~100 iterations later -- tighter patience
%     should catch that peak instead of training past it.
%
% Usage:
%   diagnoseCNNLSTMTraining('E:\ADHD200_DPARSF_Final\extracted_features.mat', 0.001, Inf, false, true, 1e-2, 3)

    if nargin < 2, lr = 0.001; end
    if nargin < 3, gradClip = Inf; end
    if nargin < 4, useSimplified = false; end
    if nargin < 5, forceFixedLength = false; end
    if nargin < 6, l2reg = 0; end
    if nargin < 7, valPatience = 10; end

    d = load(featuresMatFile);
    cohort = d.cohort;
    dynFeatsCell = d.dynFeatsCell;
    R = d.R;

    isTrain = strcmpi(cohort.split, 'train');
    y = double(cohort.diagnosis);

    % Same leak-free standardization as runModelTraining.m
    trainCells = dynFeatsCell(isTrain);
    pooledTrain = cat(1, trainCells{:});
    pooledFlat = reshape(pooledTrain, size(pooledTrain,1), []);
    muFeat = mean(pooledFlat, 1);
    sigmaFeat = std(pooledFlat, 0, 1);
    sigmaFeat(sigmaFeat == 0) = 1;

    dynFeatsCellZ = cell(size(dynFeatsCell));
    for i = 1:numel(dynFeatsCell)
        x = dynFeatsCell{i};
        xFlat = reshape(x, size(x,1), []);
        xFlatZ = (xFlat - muFeat) ./ sigmaFeat;
        dynFeatsCellZ{i} = reshape(xFlatZ, size(x));
    end

    if forceFixedLength
        minT = min(cellfun(@(x) size(x,1), dynFeatsCellZ));
        fprintf('forceFixedLength: truncating all subjects to %d timepoints (removing variable-length entirely).\n', minT);
        for i = 1:numel(dynFeatsCellZ)
            dynFeatsCellZ{i} = dynFeatsCellZ{i}(1:minT, :, :);
        end
    end

    cellCNNSeq = DataPipeline.formatForCNNSequence(dynFeatsCellZ);
    XTrainAll = cellCNNSeq(isTrain);
    yTrainAll = y(isTrain);

    % Simple 80/20 split (stratified) for this single diagnostic run
    cv = cvpartition(yTrainAll, 'HoldOut', 0.2, 'Stratify', true);
    Xtr = XTrainAll(training(cv));
    ytr = categorical(yTrainAll(training(cv)));
    Xval = XTrainAll(test(cv));
    yval = categorical(yTrainAll(test(cv)));

    fprintf('Training subjects: %d, Validation subjects: %d\n', numel(Xtr), numel(Xval));
    fprintf('Watch the training-progress window for loss/accuracy curves...\n');

    if useSimplified
        lgraph = Models.buildCNNLSTMSimplified(R, []);
        fprintf('Using SIMPLIFIED architecture (1 conv layer/32 filters, LSTM-64).\n');
    else
        lgraph = Models.buildCNNLSTM(R, []);   % T unused by this architecture
        fprintf('Using FULL architecture (3 conv layers/128-64-64 filters, LSTM-128).\n');
    end

    options = trainingOptions('adam', ...
        'InitialLearnRate', lr, ...
        'GradientThreshold', gradClip, ...
        'L2Regularization', l2reg, ...
        'MaxEpochs', 70, ...
        'MiniBatchSize', 32, ...
        'ValidationData', {Xval, yval}, ...
        'ValidationPatience', valPatience, ...
        'ValidationFrequency', 5, ...
        'OutputNetwork', 'best-validation-loss', ...
        'Shuffle', 'every-epoch', ...
        'Verbose', true, ...
        'VerboseFrequency', 10, ...
        'Plots', 'training-progress');

    net = trainNetwork(Xtr, ytr, lgraph, options);

    % Quick check: does it discriminate at all above chance on validation?
    predVal = classify(net, Xval);
    accVal = mean(predVal == yval);
    fprintf('\nFinal validation accuracy: %.3f\n', accVal);
    fprintf('Validation class balance: %d class-1, %d class-0\n', sum(yval=='1'), sum(yval=='0'));
end

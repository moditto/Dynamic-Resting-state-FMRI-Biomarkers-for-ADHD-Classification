classdef Models
    % MODELS  Deep Learning Toolbox architectures matching Figures 1-5,
    % plus a generic trainAndPredict() wrapper and a proxy fallback for
    % machines without Deep Learning Toolbox.
    %
    % NOTE ON API VERSIONS: convolution1dLayer, globalAveragePooling1dLayer,
    % and the 'DilationFactor'/'causal' padding options require a fairly
    % recent MATLAB (R2021b or later for 1-D layers). If your MATLAB is
    % older, either update, or ask me to rewrite the TCN block using
    % convolution2dLayer with a singleton width dimension as a substitute
    % (works on any version with Deep Learning Toolbox).

    methods (Static)

        function lgraph = buildCNNLSTMSimplified(R, T)
            % DIAGNOSTIC VARIANT: substantially reduced capacity, testing
            % whether the full architecture (3 conv layers 128/64/64,
            % LSTM-128) is simply too large to train successfully at
            % ~400-500 subjects. NOT the paper's specified architecture --
            % 1 conv layer (32 filters) instead of 3, GAP restored (kept
            % small: its removal was tested separately and did not fix
            % the training failure, so it's back here purely to minimize
            % parameter count for this specific test), smaller LSTM (64
            % vs 128 units) and smaller dense layer (32 vs 64 units).
            inputSize = [R 1 2];
            layers = [
                sequenceInputLayer(inputSize, 'Name', 'input')
                sequenceFoldingLayer('Name', 'fold')
                convolution2dLayer([3 1], 32, 'Padding', 'same', 'Name', 'conv1')
                reluLayer('Name', 'relu1')
                maxPooling2dLayer([2 1], 'Stride', [2 1], 'Name', 'pool1')
                globalAveragePooling2dLayer('Name', 'gap')
                sequenceUnfoldingLayer('Name', 'unfold')
                flattenLayer('Name', 'flatten')
                lstmLayer(64, 'OutputMode', 'last', 'Name', 'lstm')
                dropoutLayer(0.5, 'Name', 'drop1')
                fullyConnectedLayer(32, 'Name', 'fc1')
                reluLayer('Name', 'relu4')
                dropoutLayer(0.3, 'Name', 'drop2')
                fullyConnectedLayer(2, 'Name', 'fc2')
                softmaxLayer('Name', 'softmax')
                classificationLayer('Name', 'output')
                ];
            lgraph = layerGraph(layers);
            lgraph = connectLayers(lgraph, 'fold/miniBatchSize', 'unfold/miniBatchSize');
        end


        function lgraph = buildCNNLSTM(R, T)
            % Figure 1: CNN-LSTM. Input: cell array from
            % DataPipeline.formatForCNNSequence, each cell R x 1 x 2 x T.
            %
            % EXPERIMENTAL MODIFICATION (testing a diagnosed issue):
            % globalAveragePooling2dLayer removed. Diagnostic training
            % runs showed the model collapsing to constant majority-class
            % prediction from early in training -- GAP collapses all R
            % ROI positions into a single value per channel, discarding
            % exactly the spatial/regional pattern information that
            % matters once ALFF is whole-brain standardized (mALFF), since
            % standardization forces every subject's whole-brain average
            % to ~1.0 by construction, removing the very signal GAP would
            % otherwise summarize. The existing flattenLayer (after
            % sequenceUnfoldingLayer) now does the flattening instead,
            % preserving all pooled spatial positions. This is a
            % deviation from the paper's stated architecture (which
            % specifies Global Average Pooling) -- being tested
            % specifically to see whether it resolves the observed
            % training failure; revert to GAP if not needed once real
            % signal is confirmed reachable another way.
            inputSize = [R 1 2];
            layers = [
                sequenceInputLayer(inputSize, 'Name', 'input')
                sequenceFoldingLayer('Name', 'fold')
                convolution2dLayer([3 1], 128, 'Padding', 'same', 'Name', 'conv1')
                reluLayer('Name', 'relu1')
                convolution2dLayer([3 1], 64, 'Padding', 'same', 'Name', 'conv2')
                reluLayer('Name', 'relu2')
                convolution2dLayer([3 1], 64, 'Padding', 'same', 'Name', 'conv3')
                reluLayer('Name', 'relu3')
                maxPooling2dLayer([2 1], 'Stride', [2 1], 'Name', 'pool1')
                sequenceUnfoldingLayer('Name', 'unfold')
                flattenLayer('Name', 'flatten')
                lstmLayer(128, 'OutputMode', 'last', 'Name', 'lstm')
                dropoutLayer(0.5, 'Name', 'drop1')
                fullyConnectedLayer(64, 'Name', 'fc1')
                reluLayer('Name', 'relu4')
                dropoutLayer(0.5, 'Name', 'drop2')
                fullyConnectedLayer(2, 'Name', 'fc2')
                softmaxLayer('Name', 'softmax')
                classificationLayer('Name', 'output')
                ];
            lgraph = layerGraph(layers);
            lgraph = connectLayers(lgraph, 'fold/miniBatchSize', 'unfold/miniBatchSize');
        end


        function lgraph = buildCNNTCN(R, T)
            % Figure 2: CNN-TCN. Same encoder as CNN-LSTM, then 3 dilated
            % causal 1-D conv blocks (dilation 1,2,4) instead of LSTM.
            %
            % EXPERIMENTAL MODIFICATION: spatial globalAveragePooling2dLayer
            % removed (same reasoning as buildCNNLSTM -- see that function's
            % comment). The temporal globalAveragePooling1dLayer at the end
            % ('gap_time', aggregating across time windows after the TCN
            % blocks) is unrelated and kept as-is; it is standard TCN
            % practice, not implicated in the diagnosed issue.
            inputSize = [R 1 2];
            layers = [
                sequenceInputLayer(inputSize, 'Name', 'input')
                sequenceFoldingLayer('Name', 'fold')
                convolution2dLayer([3 1], 128, 'Padding', 'same', 'Name', 'conv1')
                reluLayer('Name', 'relu1')
                convolution2dLayer([3 1], 64, 'Padding', 'same', 'Name', 'conv2')
                reluLayer('Name', 'relu2')
                convolution2dLayer([3 1], 64, 'Padding', 'same', 'Name', 'conv3')
                reluLayer('Name', 'relu3')
                maxPooling2dLayer([2 1], 'Stride', [2 1], 'Name', 'pool1')
                sequenceUnfoldingLayer('Name', 'unfold')
                flattenLayer('Name', 'flatten')
                convolution1dLayer(3, 64, 'DilationFactor', 1, 'Padding', 'causal', 'Name', 'tcn1')
                reluLayer('Name', 'trelu1')
                convolution1dLayer(3, 64, 'DilationFactor', 2, 'Padding', 'causal', 'Name', 'tcn2')
                reluLayer('Name', 'trelu2')
                convolution1dLayer(3, 64, 'DilationFactor', 4, 'Padding', 'causal', 'Name', 'tcn3')
                reluLayer('Name', 'trelu3')
                globalAveragePooling1dLayer('Name', 'gap_time')
                fullyConnectedLayer(64, 'Name', 'fc1')
                reluLayer('Name', 'relu4')
                dropoutLayer(0.5, 'Name', 'drop1')
                fullyConnectedLayer(2, 'Name', 'fc2')
                softmaxLayer('Name', 'softmax')
                classificationLayer('Name', 'output')
                ];
            lgraph = layerGraph(layers);
            lgraph = connectLayers(lgraph, 'fold/miniBatchSize', 'unfold/miniBatchSize');
        end


        function layers = buildStandaloneCNN(R, T)
            % Figure 3: standalone CNN. Input: R x T x 2 x N array from
            % DataPipeline.formatForStandaloneCNN.
            %
            % EXPERIMENTAL MODIFICATION: globalAveragePooling2dLayer
            % replaced with an explicit flattenLayer (same reasoning as
            % buildCNNLSTM -- see that function's comment).
            layers = [
                imageInputLayer([R T 2], 'Normalization', 'none', 'Name', 'input')
                convolution2dLayer(3, 128, 'Padding', 'same', 'Name', 'conv1')
                reluLayer('Name', 'relu1')
                convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'conv2')
                reluLayer('Name', 'relu2')
                maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool1')
                flattenLayer('Name', 'flatten')
                fullyConnectedLayer(64, 'Name', 'fc1')
                reluLayer('Name', 'relu3')
                dropoutLayer(0.5, 'Name', 'drop1')
                fullyConnectedLayer(2, 'Name', 'fc2')
                softmaxLayer('Name', 'softmax')
                classificationLayer('Name', 'output')
                ];
        end


        function layers = buildStandaloneLSTM(R, T)
            % Figure 4: standalone LSTM. Input: cell array from
            % DataPipeline.formatForFlatSequence, each cell 2R x T.
            layers = [
                sequenceInputLayer(2*R, 'Name', 'input')
                lstmLayer(128, 'OutputMode', 'last', 'Name', 'lstm')
                dropoutLayer(0.5, 'Name', 'drop1')
                fullyConnectedLayer(64, 'Name', 'fc1')
                reluLayer('Name', 'relu1')
                dropoutLayer(0.5, 'Name', 'drop2')
                fullyConnectedLayer(2, 'Name', 'fc2')
                softmaxLayer('Name', 'softmax')
                classificationLayer('Name', 'output')
                ];
        end


        function layers = buildStandaloneTCN(R, T)
            % Figure 5: standalone TCN. Same input format as LSTM baseline.
            layers = [
                sequenceInputLayer(2*R, 'Name', 'input')
                convolution1dLayer(3, 64, 'DilationFactor', 1, 'Padding', 'causal', 'Name', 'tcn1')
                reluLayer('Name', 'relu1')
                convolution1dLayer(3, 64, 'DilationFactor', 2, 'Padding', 'causal', 'Name', 'tcn2')
                reluLayer('Name', 'relu2')
                convolution1dLayer(3, 64, 'DilationFactor', 4, 'Padding', 'causal', 'Name', 'tcn3')
                reluLayer('Name', 'relu3')
                globalAveragePooling1dLayer('Name', 'gap')
                fullyConnectedLayer(64, 'Name', 'fc1')
                reluLayer('Name', 'relu4')
                dropoutLayer(0.5, 'Name', 'drop1')
                fullyConnectedLayer(2, 'Name', 'fc2')
                softmaxLayer('Name', 'softmax')
                classificationLayer('Name', 'output')
                ];
        end


        function [yProb, yProbVal] = trainAndPredict(layersOrGraph, XTrain, yTrain, XVal, yVal, XTest)
            % Generic training wrapper (Deep Learning Toolbox path).
            % yTrain/yVal: categorical vectors (0/1 as categorical).
            % Returns yProb: P(class==1) on XTest, and (optionally)
            % yProbVal: P(class==1) on XVal -- used by StatsToolkit for
            % leak-free decision-threshold tuning (never tuned on XTest).
            yTrainCat = categorical(yTrain);
            yValCat = categorical(yVal);

            options = trainingOptions('adam', ...
                'InitialLearnRate', 0.001, ...
                'MaxEpochs', 70, ...
                'MiniBatchSize', 32, ...
                'ValidationData', {XVal, yValCat}, ...
                'ValidationPatience', 10, ...
                'Shuffle', 'every-epoch', ...
                'Verbose', false);

            net = trainNetwork(XTrain, yTrainCat, layersOrGraph, options);
            classNames = net.Layers(end).Classes;
            posCol = find(classNames == categorical(1));

            scores = predict(net, XTest);   % nTest x 2 (softmax outputs)
            yProb = scores(:, posCol);

            if nargout > 1
                scoresVal = predict(net, XVal);
                yProbVal = scoresVal(:, posCol);
            end
        end


        function [yProb, yProbVal] = trainAndPredictProxy(XTrain, yTrain, XTest, kind, XVal)
            % Fallback path when Deep Learning Toolbox is NOT available,
            % using Statistics and Machine Learning Toolbox instead.
            % XTrain/XTest: numeric matrices (nObs x nFeatures) -- flatten
            % your dynamic tensor first, e.g. reshape each subject's
            % T x R x 2 block to a single row vector.
            % XVal (optional): also scores this set and returns yProbVal,
            % for leak-free decision-threshold tuning.
            if nargin < 4, kind = 'nnet'; end
            switch kind
                case 'nnet'
                    % Requires R2021a+ for fitcnet
                    mdl = fitcnet(XTrain, yTrain, 'Standardize', true, ...
                        'LayerSizes', [64 32]);
                case 'svm'
                    mdl = fitcsvm(XTrain, yTrain, 'Standardize', true, ...
                        'KernelFunction', 'rbf');
                    mdl = fitPosterior(mdl);
                otherwise
                    error('Unknown proxy kind: %s', kind);
            end
            posCol = find(mdl.ClassNames == 1);

            [~, scores] = predict(mdl, XTest);
            yProb = scores(:, posCol);

            if nargout > 1 && nargin >= 5 && ~isempty(XVal)
                [~, scoresVal] = predict(mdl, XVal);
                yProbVal = scoresVal(:, posCol);
            end
        end

    end
end

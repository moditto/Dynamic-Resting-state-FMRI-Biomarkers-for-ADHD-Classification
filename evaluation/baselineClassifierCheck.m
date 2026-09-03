function baselineClassifierCheck(featuresMatFile)
% BASELINECLASSIFIERCHECK  Fast sanity check: can simple classical ML
% (linear SVM, logistic regression) find ANY discriminative signal in
% the static standardized ALFF/fALFF features? This is a cheap (seconds,
% not minutes), low-variance way to separate two possibilities:
%   (a) there's genuinely little/no signal in the features at this
%       sample size -- in which case deep learning won't find more
%   (b) real signal exists but the deep learning models aren't finding
%       it (architecture, training, or sample-size issues specific to
%       deep learning) -- in which case it's worth continuing to debug
%       that path specifically
%
% Usage:
%   baselineClassifierCheck('E:\ADHD200_DPARSF_Final\extracted_features.mat')

    d = load(featuresMatFile);
    cohort = d.cohort;
    staticFeats = d.staticFeats;   % nSubj x 2R (standardized ALFF, then fALFF)

    isTrain = strcmpi(cohort.split, 'train');
    isTest = strcmpi(cohort.split, 'test');
    y = double(cohort.diagnosis);

    Xtrain = staticFeats(isTrain, :);
    ytrain = y(isTrain);
    Xtest = staticFeats(isTest, :);
    ytest = y(isTest);

    % z-score using TRAIN stats only
    mu = mean(Xtrain, 1);
    sigma = std(Xtrain, 0, 1);
    sigma(sigma == 0) = 1;
    Xtrain = (Xtrain - mu) ./ sigma;
    Xtest = (Xtest - mu) ./ sigma;

    fprintf('=== Baseline classifier check (static ALFF/fALFF features) ===\n');
    fprintf('Train: %d subjects (%d ADHD, %d TD)\n', numel(ytrain), sum(ytrain==1), sum(ytrain==0));
    fprintf('Test:  %d subjects (%d ADHD, %d TD)\n\n', numel(ytest), sum(ytest==1), sum(ytest==0));

    % ---- 5-fold CV within train (quick, to get a stable estimate) + fixed test eval ----
    cv = cvpartition(ytrain, 'KFold', 5, 'Stratify', true);

    for modelType = {'Linear SVM', 'Logistic regression (fitclinear)', 'Random Forest'}
        name = modelType{1};
        testAccs = zeros(cv.NumTestSets,1);
        testAUCs = zeros(cv.NumTestSets,1);
        cvAccs = zeros(cv.NumTestSets,1);

        for k = 1:cv.NumTestSets
            trIdx = training(cv, k);
            valIdx = test(cv, k);

            switch name
                case 'Linear SVM'
                    mdl = fitcsvm(Xtrain(trIdx,:), ytrain(trIdx), 'KernelFunction', 'linear', 'Standardize', false);
                    mdl = fitPosterior(mdl);
                    [predVal, scoreVal] = predict(mdl, Xtrain(valIdx,:));
                    [predTest, scoreTest] = predict(mdl, Xtest);
                    posCol = find(mdl.ClassNames == 1);
                case 'Logistic regression (fitclinear)'
                    mdl = fitclinear(Xtrain(trIdx,:), ytrain(trIdx), 'Learner', 'logistic');
                    [predVal, scoreVal] = predict(mdl, Xtrain(valIdx,:));
                    [predTest, scoreTest] = predict(mdl, Xtest);
                    posCol = find(mdl.ClassNames == 1);
                case 'Random Forest'
                    mdl = TreeBagger(200, Xtrain(trIdx,:), ytrain(trIdx), 'Method', 'classification', 'OOBPrediction', 'off');
                    [predValCell, scoreVal] = predict(mdl, Xtrain(valIdx,:));
                    [predTestCell, scoreTest] = predict(mdl, Xtest);
                    predVal = str2double(predValCell);
                    predTest = str2double(predTestCell);
                    posCol = find(str2double(mdl.ClassNames) == 1);
            end

            cvAccs(k) = mean(predVal == ytrain(valIdx));
            testAccs(k) = mean(predTest == ytest);
            [~,~,~,aucVal] = perfcurve(ytest, scoreTest(:,posCol), 1);
            testAUCs(k) = aucVal;
        end

        fprintf('%s:\n', name);
        fprintf('  CV accuracy (within train):  %.3f +/- %.3f\n', mean(cvAccs), std(cvAccs));
        fprintf('  Test accuracy (fixed test):  %.3f +/- %.3f\n', mean(testAccs), std(testAccs));
        fprintf('  Test AUC (fixed test):       %.3f +/- %.3f\n\n', mean(testAUCs), std(testAUCs));
    end

    fprintf(['Interpretation: if these simple baselines also hover near chance (AUC ~0.5, ' ...
        'accuracy ~ majority-class rate), the issue is likely limited signal in the features ' ...
        'at this sample size, not a deep-learning-specific problem. If baselines clearly beat ' ...
        'chance (AUC > 0.65 or so) while deep learning does not, that points specifically to ' ...
        'the deep learning training/architecture as the remaining issue.\n']);
    fprintf('Majority-class baseline accuracy (predicting TD for everyone): %.3f\n', mean(ytest==0));
end

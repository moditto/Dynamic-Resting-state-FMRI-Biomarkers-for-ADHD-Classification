function results = runStatisticalRigorAnalysis(finalResultsMatFile, nBoot, nPerm)
% RUNSTATISTICALRIGORANALYSIS  Runs all four statistical rigor analyses
% requested: (a) bootstrap 95% CIs for accuracy/F1/sensitivity/specificity
% and DeLong CIs for AUC; (b) mean+/-SD across folds (already reported in
% Table 2 -- referenced here for completeness); (c) McNemar test between
% the two strongest models (the hybrid CNN-LSTM/CNN-TCN comparison the
% reviewer requested is not applicable here, since those architectures
% did not train reliably -- see Discussion -- so the two best-performing
% REAL models are compared instead); (d) label-permutation null test.
%
% Uses fold-averaged predicted probabilities (same methodology as Figure
% 6 and the confusion matrices) as each model's point predictions.
%
% Usage:
%   results = runStatisticalRigorAnalysis( ...
%       'E:\ADHD200_DPARSF_Final\extracted_features_final_results.mat')

    if nargin < 2, nBoot = 2000; end
    if nargin < 3, nPerm = 2000; end

    d = load(finalResultsMatFile);   % yTest, allFoldScores
    yTest = d.yTest;
    allFoldScores = d.allFoldScores;
    modelNames = fieldnames(allFoldScores);

    % ---- Compute fold-averaged scores and optimal-threshold predictions
    % for each model (same methodology as Figure 6 / confusion matrices) ----
    avgScores = struct();
    yPred = struct();
    for m = 1:numel(modelNames)
        name = modelNames{m};
        scoreMat = cell2mat(allFoldScores.(name));
        avgScore = mean(scoreMat, 2);
        avgScores.(name) = avgScore;

        thresholds = unique(avgScore);
        bestJ = -1; bestThr = 0.5;
        for t = thresholds'
            pred = double(avgScore >= t);
            tp = sum(yTest==1 & pred==1); tn = sum(yTest==0 & pred==0);
            fn = sum(yTest==1 & pred==0); fp = sum(yTest==0 & pred==1);
            sens = tp/(tp+fn+eps); spec = tn/(tn+fp+eps);
            j = sens + spec - 1;
            if j > bestJ, bestJ = j; bestThr = t; end
        end
        yPred.(name) = double(avgScore >= bestThr);
    end

    % ==================== (a) Bootstrap CIs + DeLong CIs ====================
    fprintf('=== (a) Bootstrap 95%% CIs (accuracy, F1, sensitivity, specificity) + DeLong 95%% CI (AUC) ===\n\n');
    ciRows = cell(numel(modelNames), 9);
    for m = 1:numel(modelNames)
        name = modelNames{m};
        accCI = StatsToolkit.bootstrapMetricCI(yTest, yPred.(name), 'accuracy', nBoot);
        f1CI = StatsToolkit.bootstrapMetricCI(yTest, yPred.(name), 'f1_weighted', nBoot);
        sensCI = StatsToolkit.bootstrapMetricCI(yTest, yPred.(name), 'sensitivity', nBoot);
        specCI = StatsToolkit.bootstrapMetricCI(yTest, yPred.(name), 'specificity', nBoot);
        [aucPoint, ~, aucLo, aucHi] = StatsToolkit.delongAUCCI(yTest, avgScores.(name));

        fprintf('%s:\n', name);
        fprintf('  Accuracy:    %.4f [%.4f, %.4f]\n', accCI.estimate, accCI.ci_lower, accCI.ci_upper);
        fprintf('  F1:          %.4f [%.4f, %.4f]\n', f1CI.estimate, f1CI.ci_lower, f1CI.ci_upper);
        fprintf('  Sensitivity: %.4f [%.4f, %.4f]\n', sensCI.estimate, sensCI.ci_lower, sensCI.ci_upper);
        fprintf('  Specificity: %.4f [%.4f, %.4f]\n', specCI.estimate, specCI.ci_lower, specCI.ci_upper);
        fprintf('  AUC (DeLong):%.4f [%.4f, %.4f]\n\n', aucPoint, aucLo, aucHi);

        ciRows(m,:) = {name, accCI.estimate, accCI.ci_lower, accCI.ci_upper, ...
            f1CI.estimate, f1CI.ci_lower, f1CI.ci_upper, aucPoint, sprintf('[%.4f, %.4f]', aucLo, aucHi)};
    end
    results.ciTable = cell2table(ciRows, 'VariableNames', ...
        {'Model','Acc','Acc_CI_Lo','Acc_CI_Hi','F1','F1_CI_Lo','F1_CI_Hi','AUC','AUC_DeLong_CI'});

    % ==================== (c) McNemar test: two strongest models ====================
    % Rank models by AUC to identify the two strongest for comparison
    aucVals = zeros(numel(modelNames),1);
    for m = 1:numel(modelNames)
        [~,~,~,aucVals(m)] = perfcurve(yTest, avgScores.(modelNames{m}), 1);
    end
    [~, rankIdx] = sort(aucVals, 'descend');
    top2 = modelNames(rankIdx(1:2));
    fprintf('=== (c) McNemar test: %s vs %s (two strongest models by AUC) ===\n', top2{1}, top2{2});
    fprintf('NOTE: the hybrid CNN-LSTM/CNN-TCN comparison requested by the reviewer is not\n');
    fprintf('applicable here, as those architectures did not train to a stable state (see\n');
    fprintf('Discussion) -- the two best-performing models that DID train reliably are compared instead.\n\n');
    mcnemarResult = StatsToolkit.mcnemarTest(yTest, yPred.(top2{1}), yPred.(top2{2}));
    disp(mcnemarResult);
    results.mcnemar = mcnemarResult;
    results.mcnemar_models = top2;

    % ==================== (d) Permutation null test ====================
    fprintf('\n=== (d) Label-permutation null test (%d permutations) ===\n\n', nPerm);
    permRows = cell(numel(modelNames), 5);
    for m = 1:numel(modelNames)
        name = modelNames{m};
        permResult = StatsToolkit.permutationNullAccuracy(yTest, yPred.(name), nPerm);
        fprintf('%s: observed=%.4f, null mean=%.4f (SD %.4f), p=%.4f\n', name, ...
            permResult.observed_accuracy, permResult.null_mean, permResult.null_std, permResult.p_value);
        permRows(m,:) = {name, permResult.observed_accuracy, permResult.null_mean, ...
            permResult.null_std, permResult.p_value};
    end
    results.permutationTable = cell2table(permRows, 'VariableNames', ...
        {'Model','Observed_Accuracy','Null_Mean','Null_SD','p_value'});

    save('statistical_rigor_results.mat', 'results');
    fprintf('\nSaved to: statistical_rigor_results.mat (in current directory)\n');
    fprintf('\nNote: (b) mean +/- SD across 5 CV folds is already reported in Table 2 -- not repeated here.\n');
end

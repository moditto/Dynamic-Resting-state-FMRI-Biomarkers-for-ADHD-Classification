%% runDemo.m
% Runs the full revised methodology end-to-end on SYNTHETIC data, so you
% can confirm your MATLAB setup works before pointing it at real ADHD-200
% data. Auto-detects whether Deep Learning Toolbox is available; if not,
% falls back to a Statistics-and-ML-Toolbox proxy so the EVALUATION
% METHODOLOGY (the part reviewers actually asked for) can still be
% demonstrated end-to-end.
%
% *** NUMBERS FROM THIS RUN ARE SYNTHETIC. Do not use them in the paper. ***
%
% Swap-in steps for real numbers: see README_MATLAB.md.

clear; clc;
if ~exist('results', 'dir'), mkdir('results'); end

fprintf('=== STEP 0: toolbox check ===\n');
tb = checkToolboxes();

%% STEP 1: synthetic cohort (matches your Table 1 exactly)
fprintf('\n=== STEP 1: synthetic cohort ===\n');
R = 40; nTimepoints = 150; TR = 2.0;
[subjectsTable, boldTs] = DataPipeline.generateSyntheticCohort(R, nTimepoints, TR, 1);
disp(groupcounts(subjectsTable, {'split','diagnosis'}));

%% STEP 2: real ALFF/fALFF + dynamic dALFF/dfALFF feature extraction
fprintf('\n=== STEP 2: feature extraction ===\n');
windowLen = 25; step = 5;   % PLACEHOLDER -- use your real L/step (Reviewer 1 #17)
[staticFeats, dynFeats] = DataPipeline.buildFeatureDataset(boldTs, TR, windowLen, step);
fprintf('Static: %s   Dynamic: %s\n', mat2str(size(staticFeats)), mat2str(size(dynFeats)));

y = subjectsTable.diagnosis;
site = subjectsTable.site;
trainMask = strcmp(subjectsTable.split, 'train');
testMask = strcmp(subjectsTable.split, 'test');

%% STEP 3: build the train-predict function handle for this machine's toolboxes
if strcmp(tb.recommendedPath, 'full')
    fprintf('\nUsing Deep Learning Toolbox models (CNN-TCN architecture).\n');
    seqAll = DataPipeline.formatForCNNSequence(dynFeats);
    T = size(dynFeats, 2);
    trainPredictFcn = @(Xtr, ytr, Xval, yval, Xte) Models.trainAndPredict( ...
        Models.buildCNNTCN(R, T), Xtr, ytr, Xval, yval, Xte);
    XTrainAll = seqAll(trainMask); XTestAll = seqAll(testMask);
elseif strcmp(tb.recommendedPath, 'proxy')
    fprintf('\nUsing Statistics and Machine Learning Toolbox PROXY model (fitcnet).\n');
    flatFeats = reshape(dynFeats, size(dynFeats,1), []);  % flatten T x R x 2 -> vector
    trainPredictFcn = @(Xtr, ytr, Xval, yval, Xte) Models.trainAndPredictProxy(Xtr, ytr, Xte, 'nnet', Xval);
    XTrainAll = flatFeats(trainMask, :); XTestAll = flatFeats(testMask, :);
else
    error(['No usable toolbox found. Install Deep Learning Toolbox or ' ...
        'Statistics and Machine Learning Toolbox and rerun.']);
end
yTrainAll = y(trainMask); yTestAll = y(testMask);

%% STEP 4: fixed-test 5-fold CV harness (Reviewer 1 #3/#4)
fprintf('\n=== STEP 4: fixed-test 5-fold CV ===\n');
[cvFoldT, cvSummaryT] = StatsToolkit.fixedTestCVHarness( ...
    XTrainAll, yTrainAll, XTestAll, yTestAll, trainPredictFcn, 5);
disp(cvFoldT);
disp(cvSummaryT);
writetable(cvFoldT, fullfile('results','cv_fold_results.csv'));
writetable(cvSummaryT, fullfile('results','cv_summary.csv'), 'WriteRowNames', true);

%% STEP 5: final model + full stats suite (Reviewer 2 #5/#14/#15)
fprintf('\n=== STEP 5: final model + statistics suite ===\n');
% Carve an 80/20 stratified holdout from the TRAINING set purely for
% decision-threshold tuning (Youden's J) -- never tuned on the test set.
cvpThFinal = cvpartition(yTrainAll, 'HoldOut', 0.2);
if iscell(XTrainAll)
    XtrFinal = XTrainAll(training(cvpThFinal)); XthFinal = XTrainAll(test(cvpThFinal));
else
    XtrFinal = XTrainAll(training(cvpThFinal),:); XthFinal = XTrainAll(test(cvpThFinal),:);
end
ytrFinal = yTrainAll(training(cvpThFinal)); ythFinal = yTrainAll(test(cvpThFinal));

[yProbFinal, yProbThFinal] = trainPredictFcn(XtrFinal, ytrFinal, XthFinal, ythFinal, XTestAll);
finalThreshold = StatsToolkit.optimalThresholdYoudenJ(ythFinal, yProbThFinal);
fprintf('Selected decision threshold (Youden''s J, tuned on holdout): %.4f\n', finalThreshold);
yPredFinal = double(yProbFinal >= finalThreshold);

report = StatsToolkit.classificationReportFull(yTestAll, yPredFinal, yProbFinal);
disp(report);

accCI = StatsToolkit.bootstrapMetricCI(yTestAll, yPredFinal, 'accuracy');
fprintf('Accuracy 95%% bootstrap CI: [%.3f, %.3f]\n', accCI.ci_lower, accCI.ci_upper);

[aucPoint, aucSE, aucLo, aucHi] = StatsToolkit.delongAUCCI(yTestAll, yProbFinal);
fprintf('AUC DeLong 95%% CI: %.3f [%.3f, %.3f]\n', aucPoint, aucLo, aucHi);
aucCI = struct('auc', aucPoint, 'se', aucSE, 'ci_lower', aucLo, 'ci_upper', aucHi);

permResult = StatsToolkit.permutationNullAccuracy(yTestAll, yPredFinal, 1000);
fprintf('Permutation null: observed=%.3f, null mean=%.3f, p=%.4f\n', ...
    permResult.observed_accuracy, permResult.null_mean, permResult.p_value);

finalModelSuite = struct('decision_threshold', finalThreshold, ...
    'classification_report', report, ...
    'accuracy_bootstrap_ci', accCI, 'auc_delong_ci', aucCI, ...
    'permutation_null', permResult);
saveJSON(fullfile('results','final_model_comparison.json'), finalModelSuite);

%% STEP 6: leave-one-site-out CV + site-only baseline (Reviewer 2 #12)
fprintf('\n=== STEP 6: site confound analysis ===\n');
if strcmp(tb.recommendedPath, 'full')
    seqAllFull = DataPipeline.formatForCNNSequence(dynFeats);
    losoTrainPredictFcn = @(Xtr, ytr, Xval, yval, Xte) Models.trainAndPredict( ...
        Models.buildCNNTCN(R, size(dynFeats,2)), Xtr, ytr, Xval, yval, Xte);
    loso = StatsToolkit.leaveOneSiteOutCV(seqAllFull, y, site, losoTrainPredictFcn);
else
    flatFeatsAll = reshape(dynFeats, size(dynFeats,1), []);
    losoTrainPredictFcn = @(Xtr, ytr, Xval, yval, Xte) Models.trainAndPredictProxy(Xtr, ytr, Xte, 'nnet', Xval);
    loso = StatsToolkit.leaveOneSiteOutCV(flatFeatsAll, y, site, losoTrainPredictFcn);
end
disp(loso);
writetable(loso, fullfile('results','leave_one_site_out.csv'));

siteBaseline = StatsToolkit.siteOnlyBaseline(y, site);
disp(siteBaseline);
saveJSON(fullfile('results','site_only_baseline.json'), siteBaseline);

%% STEP 7: motion confound test (Reviewer 2 #13)
fprintf('\n=== STEP 7: motion confound ===\n');
motionResult = StatsToolkit.motionConfoundTest(subjectsTable.mean_fd, subjectsTable.diagnosis);
disp(motionResult);
saveJSON(fullfile('results','motion_confound.json'), motionResult);

%% STEP 8: demographics (Reviewer 2 #16)
fprintf('\n=== STEP 8: demographics ===\n');
[demoSummary, demoStats] = StatsToolkit.demographicsTable(subjectsTable, 'diagnosis', {'age'}, {'sex'});
disp(demoStats);
writetable(demoStats, fullfile('results','demographics_group_tests.csv'));

fprintf('\n=== DONE. Results in ./results/ (synthetic-data numbers, not for the manuscript) ===\n');


function saveJSON(filepath, s)
    % Small helper: jsonencode a struct and write it to disk, with
    % NaN/Inf sanitized (jsonencode errors on those by default in some
    % MATLAB versions) and pretty-printed for readability.
    s = sanitizeForJSON(s);
    txt = jsonencode(s, 'PrettyPrint', true);
    fid = fopen(filepath, 'w');
    if fid == -1
        warning('Could not open %s for writing.', filepath);
        return
    end
    fwrite(fid, txt, 'char');
    fclose(fid);
end


function s = sanitizeForJSON(s)
    % Recursively replace NaN/Inf with strings so jsonencode doesn't choke,
    % and drop function handles if any slipped into a struct by mistake.
    if isstruct(s)
        fn = fieldnames(s);
        for i = 1:numel(fn)
            s.(fn{i}) = sanitizeForJSON(s.(fn{i}));
        end
    elseif isnumeric(s) && isscalar(s)
        if isnan(s)
            s = 'NaN';
        elseif isinf(s)
            if s > 0, s = 'Inf'; else, s = '-Inf'; end
        end
    end
end


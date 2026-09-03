classdef StatsToolkit
    % STATSTOOLKIT  MATLAB port of reviewer_response_analyses.py.
    % Every method maps to a specific reviewer comment -- see
    % methodology_for_reviewer_response.md for the mapping.

    methods (Static)

        function out = classificationReportFull(yTrue, yPred, yProb)
            % Correct formulas (fixes Reviewer 1 #7 / #15):
            %   Accuracy    = (TP+TN)/(TP+TN+FP+FN)
            %   Sensitivity = TP/(TP+FN)
            %   Specificity = TN/(TN+FP)
            yTrue = yTrue(:); yPred = yPred(:);
            tp = sum(yTrue==1 & yPred==1);
            tn = sum(yTrue==0 & yPred==0);
            fp = sum(yTrue==0 & yPred==1);
            fn = sum(yTrue==1 & yPred==0);

            out.accuracy = (tp+tn) / (tp+tn+fp+fn);
            out.sensitivity = tp / max(tp+fn, eps);
            out.specificity = tn / max(tn+fp, eps);

            % weighted F1 (2-class weighted by support)
            prec1 = tp / max(tp+fp, eps); rec1 = tp / max(tp+fn, eps);
            f1_1 = 2*prec1*rec1 / max(prec1+rec1, eps);
            prec0 = tn / max(tn+fn, eps); rec0 = tn / max(tn+fp, eps);
            f1_0 = 2*prec0*rec0 / max(prec0+rec0, eps);
            n1 = tp+fn; n0 = tn+fp; nAll = n1+n0;
            out.f1_weighted = (f1_1*n1 + f1_0*n0) / max(nAll, eps);

            out.confusion = struct('TP', tp, 'TN', tn, 'FP', fp, 'FN', fn);

            if nargin >= 3 && ~isempty(yProb)
                [~,~,~,auc] = perfcurve(yTrue, yProb, 1);
                out.auc = auc;
            end
        end


        function thr = optimalThresholdYoudenJ(yTrue, yProb)
            % Youden's J statistic (sensitivity + specificity - 1),
            % maximized over the ROC curve, to pick a decision threshold
            % instead of a naive fixed 0.5 cutoff. MUST be tuned on a
            % validation split, never on the test set -- callers below
            % (fixedTestCVHarness, leaveOneSiteOutCV) enforce this by only
            % ever passing validation-fold labels/probabilities here.
            %
            % Falls back to 0.5 if yTrue is single-class (ROC undefined)
            % or too few observations to get a meaningful curve.
            yTrue = yTrue(:); yProb = yProb(:);
            if numel(unique(yTrue)) < 2 || numel(yTrue) < 4
                thr = 0.5;
                return
            end
            [fpr, tpr, T] = perfcurve(yTrue, yProb, 1);
            J = tpr - fpr;
            [~, idx] = max(J);
            thr = T(idx);
            if isnan(thr) || isinf(thr)
                thr = 0.5;
            end
        end


        function out = bootstrapMetricCI(yTrue, yPred, metric, nBoot, alpha)
            if nargin < 4, nBoot = 2000; end
            if nargin < 5, alpha = 0.05; end
            yTrue = yTrue(:); yPred = yPred(:);
            n = numel(yTrue);
            vals = zeros(nBoot,1);
            for b = 1:nBoot
                idx = randi(n, n, 1);
                r = StatsToolkit.classificationReportFull(yTrue(idx), yPred(idx));
                vals(b) = r.(metric);
            end
            pointR = StatsToolkit.classificationReportFull(yTrue, yPred);
            out.estimate = pointR.(metric);
            out.ci_lower = prctile(vals, 100*alpha/2);
            out.ci_upper = prctile(vals, 100*(1-alpha/2));
            out.n_boot = nBoot;
        end


        function [auc, se, ciLower, ciUpper] = delongAUCCI(yTrue, yScore, alpha)
            % 95% CI for AUC via DeLong's method.
            if nargin < 3, alpha = 0.05; end
            [auc, var_, ~, ~] = StatsToolkit.delongVariance(yTrue, yScore);
            se = sqrt(var_);
            z = norminv(1 - alpha/2);
            ciLower = auc - z*se;
            ciUpper = auc + z*se;
        end


        function out = delongAUCCompare(yTrue, yScore1, yScore2)
            % Paired DeLong test: does AUC1 differ from AUC2 on the SAME
            % test set? (e.g. CNN-TCN vs CNN-LSTM)
            [auc1, var1, v01_1, v10_1] = StatsToolkit.delongVariance(yTrue, yScore1);
            [auc2, var2, v01_2, v10_2] = StatsToolkit.delongVariance(yTrue, yScore2);

            if numel(v01_1) > 1
                c01 = cov(v01_1, v01_2); cov01 = c01(1,2) / numel(v01_1);
            else
                cov01 = 0;
            end
            if numel(v10_1) > 1
                c10 = cov(v10_1, v10_2); cov10 = c10(1,2) / numel(v10_1);
            else
                cov10 = 0;
            end
            varDiff = var1 + var2 - 2*(cov01 + cov10);
            diffAuc = auc1 - auc2;
            seDiff = sqrt(max(varDiff, 1e-12));
            z = diffAuc / seDiff;
            p = 2*(1 - normcdf(abs(z)));

            out.auc_1 = auc1; out.auc_2 = auc2; out.diff = diffAuc;
            out.z = z; out.p_value = p;
        end


        function [auc, varAuc, v01, v10] = delongVariance(yTrue, yScore)
            % Core DeLong covariance computation (Sun & Xu, 2014).
            yTrue = yTrue(:); yScore = yScore(:);
            pos = yScore(yTrue==1);
            neg = yScore(yTrue==0);
            m = numel(pos); n = numel(neg);

            tx = StatsToolkit.midrank(pos);
            ty = StatsToolkit.midrank(neg);
            tz = StatsToolkit.midrank([pos; neg]);

            v01 = (tz(1:m) - tx) / n;
            v10 = 1 - (tz(m+1:end) - ty) / m;

            auc = mean(v01);
            if m > 1, s01 = var(v01) / m; else, s01 = 0; end
            if n > 1, s10 = var(v10) / n; else, s10 = 0; end
            varAuc = s01 + s10;
        end


        function T = midrank(x)
            [Z, J] = sort(x);
            n = numel(x);
            T = zeros(n,1);
            i = 1;
            while i <= n
                j = i;
                while j <= n && Z(j) == Z(i)
                    j = j + 1;
                end
                T(i:j-1) = 0.5*(i + (j-1)) ;
                i = j;
            end
            out = zeros(n,1);
            out(J) = T;
            T = out;
        end


        function out = mcnemarTest(yTrue, yPred1, yPred2)
            yTrue = yTrue(:); yPred1 = yPred1(:); yPred2 = yPred2(:);
            correct1 = (yPred1 == yTrue);
            correct2 = (yPred2 == yTrue);
            b = sum(correct1 & ~correct2);
            c = sum(~correct1 & correct2);
            n = b + c;
            out.b = b; out.c = c; out.n_discordant = n;
            if n == 0
                out.p_value = 1.0; out.note = 'no discordant pairs';
                return
            end
            if n < 25
                p = 2 * binocdf(min(b,c), n, 0.5);
                out.p_value = min(p, 1.0);
                out.method = 'exact binomial';
            else
                stat = (abs(b-c) - 1)^2 / n;
                out.statistic = stat;
                out.p_value = 1 - chi2cdf(stat, 1);
                out.method = 'chi2 (continuity-corrected)';
            end
        end


        function out = permutationNullAccuracy(yTrue, yPred, nPerm)
            if nargin < 3, nPerm = 2000; end
            yTrue = yTrue(:); yPred = yPred(:);
            observed = mean(yTrue == yPred);
            nullAccs = zeros(nPerm,1);
            for i = 1:nPerm
                permLabels = yTrue(randperm(numel(yTrue)));
                nullAccs(i) = mean(permLabels == yPred);
            end
            out.observed_accuracy = observed;
            out.null_mean = mean(nullAccs);
            out.null_std = std(nullAccs);
            out.p_value = (sum(nullAccs >= observed) + 1) / (nPerm + 1);
            out.n_perm = nPerm;
        end


        function [foldT, summaryT, foldScores] = fixedTestCVHarness(XTrain, yTrain, XTest, yTest, trainPredictFcn, nSplits)
            % 5-fold CV WITHIN the training set; each fold's model is
            % evaluated on the SAME fixed held-out test set. Returns
            % per-fold metrics and a mean +/- SD summary (Reviewer 1 #3/#4).
            %
            % foldScores: 1 x nSplits cell array, each cell the raw
            %   predicted probability vector (yProbTe) for that fold on
            %   the test set -- needed to plot real ROC curves (e.g. via
            %   perfcurve) rather than just reporting a scalar AUC.
            %
            % trainPredictFcn: @(XTr,yTr,XVal,yVal,XTe) -> [yProbTe, yProbVal]
            %   Must support a SECOND output (yProbVal, predictions on the
            %   validation fold) so the decision threshold can be tuned via
            %   Youden's J on the validation fold, then applied to the test
            %   set -- never tuned directly on the test set.
            % XTrain/XTest: numeric matrix (nObs x nFeat) or cell array,
            % whichever your trainPredictFcn expects.
            if nargin < 6, nSplits = 5; end
            yTrain = yTrain(:); yTest = yTest(:);
            cvp = cvpartition(yTrain, 'KFold', nSplits);

            rows = cell(nSplits, 7);
            foldScores = cell(1, nSplits);
            for k = 1:nSplits
                trIdx = training(cvp, k);
                valIdx = test(cvp, k);
                if iscell(XTrain)
                    Xtr = XTrain(trIdx); Xval = XTrain(valIdx);
                elseif ndims(XTrain) == 4
                    % Image-array convention (H x W x C x nObs), e.g. the
                    % standalone CNN's imageInputLayer input -- subjects
                    % indexed along the 4th dimension, not the 1st.
                    Xtr = XTrain(:,:,:,trIdx); Xval = XTrain(:,:,:,valIdx);
                else
                    Xtr = XTrain(trIdx,:); Xval = XTrain(valIdx,:);
                end
                ytr = yTrain(trIdx); yval = yTrain(valIdx);

                [yProbTe, yProbVal] = trainPredictFcn(Xtr, ytr, Xval, yval, XTest);
                thr = StatsToolkit.optimalThresholdYoudenJ(yval, yProbVal);
                yPred = double(yProbTe >= thr);
                r = StatsToolkit.classificationReportFull(yTest, yPred, yProbTe);
                rows(k,:) = {k, r.accuracy, r.sensitivity, r.specificity, r.f1_weighted, r.auc, thr};
                foldScores{k} = yProbTe(:);
            end
            foldT = cell2table(rows, 'VariableNames', ...
                {'fold','accuracy','sensitivity','specificity','f1_weighted','auc','threshold'});

            metricNames = {'accuracy','sensitivity','specificity','f1_weighted','auc','threshold'};
            means = varfun(@mean, foldT(:, metricNames));
            stds = varfun(@std, foldT(:, metricNames));
            means.Properties.VariableNames = metricNames;   % varfun prefixes names
            stds.Properties.VariableNames = metricNames;    % (e.g. "mean_accuracy") --
            summaryT = [means; stds];                       % must match before vertcat
            summaryT.Properties.RowNames = {'mean','std'};
        end


        function T = leaveOneSiteOutCV(XTrainFcn, y, siteLabels, trainPredictFcn)
            % XTrainFcn: numeric matrix or cell array of features, indexable
            %            with logical/row indices matching y and siteLabels.
            % trainPredictFcn: @(XTr,yTr,XVal,yVal,XTe) -> [yProbTe, yProbVal]
            %   Same 5-arg / 2-output contract as fixedTestCVHarness. For
            %   each held-out site, an 80/20 stratified split of the
            %   REMAINING (training) sites is carved off purely for
            %   threshold tuning (Youden's J) -- the held-out test site is
            %   never used to pick the threshold, only to evaluate it.
            sites = unique(siteLabels);
            rows = {};
            for i = 1:numel(sites)
                s = sites{i};
                testMask = strcmp(siteLabels, s);
                trainMask = ~testMask;

                yTrainSites = y(trainMask);
                cvpTh = cvpartition(yTrainSites, 'HoldOut', 0.2);
                trSubIdx = training(cvpTh);   % index WITHIN trainMask subjects
                thSubIdx = test(cvpTh);

                trainIdxFull = find(trainMask);
                testIdxFull = find(testMask);
                trIdxFull = trainIdxFull(trSubIdx);
                thIdxFull = trainIdxFull(thSubIdx);

                if iscell(XTrainFcn)
                    Xtr = XTrainFcn(trIdxFull); Xth = XTrainFcn(thIdxFull); Xte = XTrainFcn(testIdxFull);
                else
                    Xtr = XTrainFcn(trIdxFull,:); Xth = XTrainFcn(thIdxFull,:); Xte = XTrainFcn(testIdxFull,:);
                end
                ytr = y(trIdxFull); yth = y(thIdxFull); yte = y(testIdxFull);

                [yProb, yProbTh] = trainPredictFcn(Xtr, ytr, Xth, yth, Xte);
                thr = StatsToolkit.optimalThresholdYoudenJ(yth, yProbTh);
                yPred = double(yProb >= thr);
                r = StatsToolkit.classificationReportFull(yte, yPred, yProb);
                rows(end+1,:) = {s, numel(yte), r.accuracy, r.sensitivity, r.specificity, r.f1_weighted, r.auc, thr}; %#ok<AGROW>
            end
            T = cell2table(rows, 'VariableNames', ...
                {'held_out_site','n_test','accuracy','sensitivity','specificity','f1_weighted','auc','threshold'});
        end


        function out = siteOnlyBaseline(y, siteLabels, nSplits)
            % Logistic regression on SITE DUMMY VARIABLES ONLY (no imaging
            % features) -- quantifies accuracy achievable from site
            % structure alone (Reviewer 2 #12).
            if nargin < 3, nSplits = 5; end
            sites = unique(siteLabels);
            dummies = zeros(numel(siteLabels), numel(sites));
            for i = 1:numel(sites)
                dummies(:,i) = strcmp(siteLabels, sites{i});
            end
            y = y(:);
            cvp = cvpartition(y, 'KFold', nSplits);
            accs = zeros(nSplits,1); aucs = zeros(nSplits,1);
            for k = 1:nSplits
                trIdx = training(cvp, k); teIdx = test(cvp, k);
                mdl = fitclinear(dummies(trIdx,:), y(trIdx), 'Learner', 'logistic');
                [yPred, scores] = predict(mdl, dummies(teIdx,:));
                posCol = find(mdl.ClassNames == 1);
                yProb = scores(:, posCol);
                accs(k) = mean(yPred == y(teIdx));
                [~,~,~,aucK] = perfcurve(y(teIdx), yProb, 1);
                aucs(k) = aucK;
            end
            out.site_only_accuracy_mean = mean(accs);
            out.site_only_accuracy_std = std(accs);
            out.site_only_auc_mean = mean(aucs);
            out.site_only_auc_std = std(aucs);
            out.note = ['Compare directly against the pooled CNN-TCN accuracy. A high ' ...
                'site-only accuracy here means part of the headline result may reflect ' ...
                'site/scanner signatures rather than ADHD-specific neural signal.'];
        end


        function out = motionConfoundTest(meanFD, diagnosisGroup)
            meanFD = meanFD(:); diagnosisGroup = diagnosisGroup(:);
            adhdFD = meanFD(diagnosisGroup == 1);
            tdFD = meanFD(diagnosisGroup == 0);
            [p, ~, stats] = ranksum(adhdFD, tdFD); % Mann-Whitney U (Wilcoxon rank-sum)
            out.adhd_mean_fd = mean(adhdFD); out.adhd_sd_fd = std(adhdFD);
            out.td_mean_fd = mean(tdFD); out.td_sd_fd = std(tdFD);
            out.p_value = p;
            out.ranksum_statistic = stats.ranksum;
            out.interpretation = ['If p < .05, ADHD and TD groups differ in motion; report ' ...
                'this and either (a) add mean FD as a covariate/regressor in the classifier, ' ...
                'or (b) re-run classification on a motion-matched subsample.'];
        end


        function [summaryT, statsT] = demographicsTable(subjectsTable, groupCol, continuousCols, categoricalCols)
            if nargin < 3, continuousCols = {'age'}; end
            if nargin < 4, categoricalCols = {'sex'}; end
            groups = unique(subjectsTable.(groupCol));

            summaryRows = {};
            statsRows = {};

            for c = 1:numel(continuousCols)
                col = continuousCols{c};
                row = {col};
                for g = 1:numel(groups)
                    vals = subjectsTable.(col)(subjectsTable.(groupCol) == groups(g));
                    row{end+1} = mean(vals); %#ok<AGROW>
                    row{end+1} = std(vals); %#ok<AGROW>
                end
                summaryRows(end+1,:) = {row}; %#ok<AGROW>
                if numel(groups) == 2
                    a = subjectsTable.(col)(subjectsTable.(groupCol) == groups(1));
                    b = subjectsTable.(col)(subjectsTable.(groupCol) == groups(2));
                    [p, ~, st] = ranksum(a, b);
                    statsRows(end+1,:) = {col, 'Mann-Whitney U', st.ranksum, p}; %#ok<AGROW>
                end
            end

            for c = 1:numel(categoricalCols)
                col = categoricalCols{c};
                [tbl, chi2, p] = crosstab(subjectsTable.(groupCol), subjectsTable.(col));
                statsRows(end+1,:) = {col, 'chi-square', chi2, p}; %#ok<AGROW>
            end

            statsT = cell2table(statsRows, 'VariableNames', {'variable','test','statistic','p_value'});
            % NOTE: summaryRows kept as raw cell rows (heterogeneous
            % per-continuous/categorical shape) -- print or restructure
            % as needed for your table; kept simple here for portability.
            summaryT = summaryRows;
        end

    end
end

function out = runSiteOnlyBaseline(cohortCSV, nSplits)
% RUNSITEONLYBASELINE  Predicts diagnosis from SITE MEMBERSHIP ALONE (one-
% hot site dummy variables, no imaging features whatsoever), via 5-fold
% CV. Quantifies how much accuracy is achievable purely from site/scanner
% structure -- directly answering the reviewer's request to distinguish
% real ADHD-related signal from site confound.
%
% Usage:
%   out = runSiteOnlyBaseline('E:\ADHD200_DPARSF_Final\final_cohort_postmotion.csv')

    if nargin < 2, nSplits = 5; end

    cohort = readtable(cohortCSV, 'Delimiter', ',');
    if ismember('final_included', cohort.Properties.VariableNames)
        cohort.final_included = logical(cohort.final_included);
        cohort = cohort(cohort.final_included, :);
    end

    y = double(cohort.diagnosis);
    siteLabels = cellstr(string(cohort.site));   % Peking combined, matching Table 1

    fprintf('Sites: %s\n', strjoin(unique(siteLabels), ', '));
    fprintf('N = %d (%d ADHD, %d TD)\n\n', numel(y), sum(y==1), sum(y==0));

    out = StatsToolkit.siteOnlyBaseline(y, siteLabels, nSplits);

    fprintf('=== Site-only baseline (diagnosis predicted from site membership alone) ===\n');
    fprintf('Accuracy: %.2f%% +/- %.2f%%\n', out.site_only_accuracy_mean*100, out.site_only_accuracy_std*100);
    fprintf('AUC:      %.4f +/- %.4f\n', out.site_only_auc_mean, out.site_only_auc_std);
    fprintf('\n%s\n', out.note);

    save('site_only_baseline_results.mat', 'out');
    fprintf('\nSaved to: site_only_baseline_results.mat (in current directory)\n');
end

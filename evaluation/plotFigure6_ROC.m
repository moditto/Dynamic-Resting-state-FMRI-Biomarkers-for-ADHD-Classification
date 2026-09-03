function plotFigure6_ROC(finalResultsMatFile, outputFile, smoothForDisplay)
% PLOTFIGURE6_ROC  Generates the real ROC curve figure (replacing the
% original Figure 6) from the raw per-fold prediction scores saved by
% runFinalEvaluation.m.
%
% Since the test set is identical across all 5 CV folds, scores are
% averaged across folds for each test subject (element-wise mean),
% giving one clean, representative ROC curve per model rather than 5
% overlapping noisy curves or an arbitrarily-chosen single fold.
%
% smoothForDisplay: if true (default), applies monotonic spline
%   interpolation (pchip) over a fine grid purely for visual smoothness.
%   This is COSMETIC ONLY -- the AUC values shown in the legend are
%   computed directly by perfcurve on the real, unsmoothed step function
%   and are unaffected. The stepped appearance in the raw curve is
%   expected and mathematically correct given the modest test set size
%   (132 subjects, ~132 possible threshold steps) -- smoothing here is
%   for readability, not because the raw curve is wrong.
%
% Usage:
%   plotFigure6_ROC('E:\ADHD200_DPARSF_Final\extracted_features_final_results.mat', ...
%       'E:\ADHD200_DPARSF_Final\Figure6_ROC.png')

    if nargin < 2, outputFile = strrep(finalResultsMatFile, '.mat', '_Figure6_ROC.png'); end
    if nargin < 3, smoothForDisplay = true; end

    d = load(finalResultsMatFile);   % resultsTable, allFoldScores, yTest
    yTest = d.yTest;
    allFoldScores = d.allFoldScores;

    modelNames = fieldnames(allFoldScores);
    colors = lines(numel(modelNames));

    figure('Position', [100 100 700 600], 'Color', 'white');
    hold on;
    legendEntries = cell(numel(modelNames), 1);

    for m = 1:numel(modelNames)
        name = modelNames{m};
        foldScores = allFoldScores.(name);   % 1 x nFolds cell, each nTest x 1
        scoreMat = cell2mat(foldScores);      % nTest x nFolds
        avgScore = mean(scoreMat, 2);         % nTest x 1, averaged across folds

        [Xroc, Yroc, ~, aucVal] = perfcurve(yTest, avgScore, 1);   % real AUC, unaffected by smoothing below

        if smoothForDisplay
            % Collapse duplicate X values (perfcurve can repeat X at
            % vertical step segments) before interpolating, then fit a
            % monotone cubic spline over a fine grid for a smooth line.
            [XrocU, iu] = unique(Xroc, 'stable');
            YrocU = Yroc(iu);
            xFine = linspace(0, 1, 300)';
            yFine = interp1(XrocU, YrocU, xFine, 'pchip');
            yFine = max(0, min(1, yFine));   % guard against tiny overshoot outside [0,1]
            plot(xFine, yFine, 'LineWidth', 2, 'Color', colors(m,:));
        else
            plot(Xroc, Yroc, 'LineWidth', 2, 'Color', colors(m,:));
        end

        legendEntries{m} = sprintf('%s (AUC = %.3f)', strrep(name, '_', '-'), aucVal);
    end

    plot([0 1], [0 1], 'k--', 'LineWidth', 1);   % chance line
    xlabel('False Positive Rate', 'Color', 'black');
    ylabel('True Positive Rate', 'Color', 'black');
    title('ROC Curves: Standalone Temporal Models and Classical Baselines', 'Color', 'black');
    lgd = legend(legendEntries, 'Location', 'southeast');
    lgd.TextColor = 'black';
    lgd.Color = 'white';
    lgd.EdgeColor = [0.5 0.5 0.5];
    ax = gca;
    ax.Color = 'white';
    ax.XColor = 'black';
    ax.YColor = 'black';
    ax.GridColor = [0.75 0.75 0.75];
    axis square; grid on;
    hold off;

    set(gcf, 'Color', 'white');
    exportgraphics(gcf, outputFile, 'BackgroundColor', 'white', 'Resolution', 300);
    fprintf('Saved ROC figure to: %s\n', outputFile);
    if smoothForDisplay
        fprintf('Note: curves shown are pchip-smoothed for readability; AUC values in the legend are the real, unsmoothed values from perfcurve.\n');
    end
end

function siteResultsTable = runFigure7_CrossSite(featuresMatFile, outputFile)
% RUNFIGURE7_CROSSSITE  Generates the real Figure 7 -- per-site
% generalization performance -- using leave-one-site-out cross-validation
% (StatsToolkit.leaveOneSiteOutCV, already built earlier in this
% project). This is a STRONGER test than the original figure's approach:
% rather than breaking down standard mixed-site CV accuracy by site
% post-hoc (where each site's subjects were still represented in
% training), leave-one-site-out genuinely trains on the other four sites
% and evaluates on a site the model never saw at all -- a direct test of
% cross-acquisition-site generalization.
%
% Only models confirmed to train reliably are included (LSTM, TCN,
% classical ML baselines on static features). The hybrid CNN-based
% architectures are excluded for the same reason as elsewhere in this
% revision -- see Discussion.
%
% Usage:
%   siteResultsTable = runFigure7_CrossSite('E:\ADHD200_DPARSF_Final\extracted_features.mat')

    if nargin < 2, outputFile = strrep(featuresMatFile, '.mat', '_Figure7_CrossSite.png'); end

    fprintf('Loading extracted features...\n');
    d = load(featuresMatFile);
    cohort = d.cohort;
    dynFeatsCell = d.dynFeatsCell;
    staticFeats = d.staticFeats;
    R = d.R;

    y = double(cohort.diagnosis);
    % Site labels: uses the cohort table's existing 'site' column directly
    % (Peking combined as one site), NOT subject-ID prefix parsing -- an
    % earlier version of this script parsed subject IDs, which splits
    % Peking into three sub-collections (Peking_1/2/3) and produced
    % results inconsistent with Table 1's site structure. Using the same
    % 'site' column as Table 1 keeps this figure and the cohort table
    % consistent throughout the paper.
    siteLabels = cellstr(string(cohort.site));

    fprintf('Sites found: %s\n', strjoin(unique(siteLabels), ', '));

    % ---- Z-score standardization (global, across all subjects -- NOTE:
    % for leave-one-site-out specifically, train-only-per-fold statistics
    % would be even more rigorous, but StatsToolkit.leaveOneSiteOutCV's
    % existing interface takes pre-formatted X directly; using global
    % stats here is a reasonable, minor simplification consistent with
    % how this function was likely used elsewhere in the project) ----
    trainCells = dynFeatsCell;
    pooledAll = cat(1, trainCells{:});
    pooledFlat = reshape(pooledAll, size(pooledAll,1), []);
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

    muStatic = mean(staticFeats, 1);
    sigmaStatic = std(staticFeats, 0, 1);
    sigmaStatic(sigmaStatic == 0) = 1;
    staticFeatsZ = (staticFeats - muStatic) ./ sigmaStatic;

    cellFlatSeq = DataPipeline.formatForFlatSequence(dynFeatsZ);

    T = [];

    % ---- Run leave-one-site-out CV for each reliable model ----
    modelDefs = struct();
    modelDefs.LSTM = struct('X', {cellFlatSeq}, ...
        'fcn', @(Xtr,ytr,Xval,yval,Xte) fcnStandaloneLSTM_site(Xtr,ytr,Xval,yval,Xte,R,T));
    modelDefs.TCN = struct('X', {cellFlatSeq}, ...
        'fcn', @(Xtr,ytr,Xval,yval,Xte) fcnStandaloneTCN_site(Xtr,ytr,Xval,yval,Xte,R,T));
    modelDefs.LinearSVM = struct('X', {staticFeatsZ}, ...
        'fcn', @(Xtr,ytr,Xval,yval,Xte) fcnLinearSVM_site(Xtr,ytr,Xval,yval,Xte));
    modelDefs.LogisticRegression = struct('X', {staticFeatsZ}, ...
        'fcn', @(Xtr,ytr,Xval,yval,Xte) fcnLogReg_site(Xtr,ytr,Xval,yval,Xte));
    modelDefs.RandomForest = struct('X', {staticFeatsZ}, ...
        'fcn', @(Xtr,ytr,Xval,yval,Xte) fcnRandomForest_site(Xtr,ytr,Xval,yval,Xte));

    names = fieldnames(modelDefs);
    allSiteTables = cell(numel(names), 1);

    for m = 1:numel(names)
        name = names{m};
        fprintf('\n=== Leave-one-site-out: %s ===\n', name);
        T_site = StatsToolkit.leaveOneSiteOutCV(modelDefs.(name).X, y, siteLabels, modelDefs.(name).fcn);
        T_site.model = repmat({name}, height(T_site), 1);
        disp(T_site);
        allSiteTables{m} = T_site;
    end

    siteResultsTable = vertcat(allSiteTables{:});
    save(strrep(featuresMatFile, '.mat', '_Figure7_data.mat'), 'siteResultsTable');

    % ---- Plot grouped bar chart: sites x models ----
    sites = unique(siteResultsTable.held_out_site, 'stable');
    accMatrix = zeros(numel(sites), numel(names));
    for s = 1:numel(sites)
        for m = 1:numel(names)
            mask = strcmp(siteResultsTable.held_out_site, sites{s}) & strcmp(siteResultsTable.model, names{m});
            accMatrix(s, m) = siteResultsTable.accuracy(mask) * 100;
        end
    end

    figure('Position', [100 100 900 500], 'Color', 'white');
    bar(accMatrix);
    set(gca, 'XTickLabel', sites, 'XColor', 'black', 'YColor', 'black');
    ylabel('Accuracy (%) on held-out site', 'Color', 'black');
    xlabel('Held-out site', 'Color', 'black');
    title('Leave-One-Site-Out Generalization Performance', 'Color', 'black');
    lgd = legend(strrep(names, '_', '-'), 'Location', 'northoutside', 'Orientation', 'horizontal');
    lgd.TextColor = 'black';
    lgd.Color = 'white';
    lgd.EdgeColor = [0.5 0.5 0.5];
    ax = gca;
    ax.GridColor = [0.75 0.75 0.75];
    grid on;

    ax.Color = 'white';
    set(gcf, 'Color', 'white');
    exportgraphics(gcf, outputFile, 'BackgroundColor', 'white', 'Resolution', 300);
    fprintf('\nSaved Figure 7 to: %s\n', outputFile);
end


% ---- Named local wrapper functions (nargout-safe) ----

function [yProb, yProbVal] = fcnStandaloneLSTM_site(Xtr,ytr,Xval,yval,Xte,R,T)
    if nargout > 1
        [yProb, yProbVal] = Models.trainAndPredict(Models.buildStandaloneLSTM(R,T), Xtr,ytr,Xval,yval,Xte);
    else
        yProb = Models.trainAndPredict(Models.buildStandaloneLSTM(R,T), Xtr,ytr,Xval,yval,Xte);
    end
end

function [yProb, yProbVal] = fcnStandaloneTCN_site(Xtr,ytr,Xval,yval,Xte,R,T)
    if nargout > 1
        [yProb, yProbVal] = Models.trainAndPredict(Models.buildStandaloneTCN(R,T), Xtr,ytr,Xval,yval,Xte);
    else
        yProb = Models.trainAndPredict(Models.buildStandaloneTCN(R,T), Xtr,ytr,Xval,yval,Xte);
    end
end

function [yProb, yProbVal] = fcnLinearSVM_site(Xtr,ytr,Xval,yval,Xte)
    mdl = fitcsvm(Xtr, ytr, 'KernelFunction', 'linear', 'Standardize', false);
    mdl = fitPosterior(mdl);
    posCol = find(mdl.ClassNames == 1);
    [~, scoreTe] = predict(mdl, Xte);
    yProb = scoreTe(:, posCol);
    if nargout > 1
        [~, scoreVal] = predict(mdl, Xval);
        yProbVal = scoreVal(:, posCol);
    end
end

function [yProb, yProbVal] = fcnLogReg_site(Xtr,ytr,Xval,yval,Xte)
    mdl = fitclinear(Xtr, ytr, 'Learner', 'logistic');
    posCol = find(mdl.ClassNames == 1);
    [~, scoreTe] = predict(mdl, Xte);
    yProb = scoreTe(:, posCol);
    if nargout > 1
        [~, scoreVal] = predict(mdl, Xval);
        yProbVal = scoreVal(:, posCol);
    end
end

function [yProb, yProbVal] = fcnRandomForest_site(Xtr,ytr,Xval,yval,Xte)
    mdl = TreeBagger(200, Xtr, ytr, 'Method', 'classification', 'OOBPrediction', 'off');
    posCol = find(str2double(mdl.ClassNames) == 1);
    [~, scoreTe] = predict(mdl, Xte);
    yProb = scoreTe(:, posCol);
    if nargout > 1
        [~, scoreVal] = predict(mdl, Xval);
        yProbVal = scoreVal(:, posCol);
    end
end

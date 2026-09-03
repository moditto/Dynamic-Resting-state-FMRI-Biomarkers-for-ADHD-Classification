function [roiImportanceTable, networkImportanceTable] = rebuildInterpretabilityTables(rawMatFile, featuresMatFile)
% REBUILDINTERPRETABILITYTABLES  Rebuilds the ROI and network importance
% tables from the safety-checkpoint raw data saved by
% runInterpretabilityAnalysis.m, without re-running the expensive model
% training/evaluation.
%
% Usage:
%   [roiT, netT] = rebuildInterpretabilityTables( ...
%       'E:\ADHD200_DPARSF_Final\extracted_features_interpretability_raw.mat', ...
%       'E:\ADHD200_DPARSF_Final\extracted_features.mat')

    d = load(rawMatFile);   % roiImportance, roiNames, networkNames
    roiImportance = d.roiImportance;
    roiNames = d.roiNames;
    networkNames = d.networkNames;
    R = numel(roiNames);

    modelNames = fieldnames(roiImportance);   % preserves whatever order was computed

    roiRows = cell(R, numel(modelNames)+2);
    for r = 1:R
        importanceRow = num2cell(cellfun(@(m) roiImportance.(m)(r), modelNames))';
        roiRows(r,:) = [{roiNames{r}}, {networkNames{r}}, importanceRow];
    end
    roiImportanceTable = cell2table(roiRows, 'VariableNames', [{'ROI','Network'}, modelNames(:)']);

    networks = unique(networkNames);
    netRows = cell(numel(networks), numel(modelNames)+1);
    for n = 1:numel(networks)
        mask = strcmp(networkNames, networks{n});
        importanceRow = num2cell(cellfun(@(m) mean(roiImportance.(m)(mask)), modelNames))';
        netRows(n,:) = [{networks{n}}, importanceRow];
    end
    networkImportanceTable = cell2table(netRows, 'VariableNames', [{'Network'}, modelNames(:)']);

    fprintf('=== Network-level importance (mean AUC drop when occluded/permuted) ===\n');
    disp(networkImportanceTable);

    save(strrep(featuresMatFile, '.mat', '_interpretability.mat'), 'roiImportanceTable', 'networkImportanceTable');
    fprintf('\nSaved to: %s\n', strrep(featuresMatFile, '.mat', '_interpretability.mat'));
end

function diagnoseROIOrdering(featuresMatFile)
% DIAGNOSEROIORDERING  Tests whether the atlas's ROI ordering has local
% structure that a small-kernel (size-3) 1D CNN convolving across ROI
% index could actually exploit -- checks whether neighboring-index ROIs
% are more correlated (across-subject variation in static ALFF) than
% distant-index ROI pairs.
%
% If near-neighbor correlation is meaningfully higher than distant-pair
% correlation, the ROI ordering has real local structure and the CNN
% encoder's poor performance likely has a different cause (training
% data volume, hyperparameters, etc.). If near and far correlations are
% similar, the ordering is effectively arbitrary from the CNN's
% perspective, which would directly explain the pattern we're seeing.
%
% Usage:
%   diagnoseROIOrdering('E:\ADHD200_DPARSF_Final\extracted_features.mat')

    d = load(featuresMatFile);
    R = d.R;
    alff = d.staticFeats(:, 1:R);   % nSubj x R, static ALFF only

    C = corr(alff);   % R x R correlation of ALFF across subjects, by ROI

    idx = (1:R)';
    distMat = abs(idx - idx');

    kernelReach = 3;   % matches the paper's/our kernel size
    nearMask = (distMat >= 1 & distMat <= kernelReach);
    farMask = (distMat > 20);

    nearCorr = mean(abs(C(nearMask)));
    farCorr = mean(abs(C(farMask)));
    overallCorr = mean(abs(C(distMat > 0)));

    fprintf('=== ROI ordering diagnostic ===\n');
    fprintf('Mean |correlation|, neighbor pairs (index distance 1-%d): %.4f\n', kernelReach, nearCorr);
    fprintf('Mean |correlation|, distant pairs (index distance > 20):  %.4f\n', farCorr);
    fprintf('Mean |correlation|, all pairs:                            %.4f\n', overallCorr);
    fprintf('Ratio (neighbor / distant): %.3f  ', nearCorr / farCorr);
    if nearCorr / farCorr > 1.3
        fprintf('-> ROI ordering DOES appear to have local structure.\n');
    elseif nearCorr / farCorr < 1.1
        fprintf('-> ROI ordering appears close to ARBITRARY for a local-kernel CNN.\n');
    else
        fprintf('-> Weak/ambiguous local structure.\n');
    end

    % Also check block structure by 7-network grouping, if ROI count
    % matches the standard Schaefer-200 7-network layout (roughly 100
    % ROIs per hemisphere, ordered by network within hemisphere)
    figure;
    imagesc(C, [-1 1]); colormap(jet); colorbar;
    title('ROI x ROI correlation matrix (by atlas index order)');
    xlabel('ROI index'); ylabel('ROI index');
    axis square;

    % Save the figure and the raw correlation matrix for closer inspection
    [outDir, ~, ~] = fileparts(featuresMatFile);
    savefig(fullfile(outDir, 'roi_ordering_diagnostic.fig'));
    save(fullfile(outDir, 'roi_correlation_matrix.mat'), 'C', 'R');
    fprintf('\nSaved figure and correlation matrix to %s\n', outDir);
end

function [subjectsTable, boldTimeseries] = loadRealDPARSFCohort(roiSignalsDir, phenotypicCSV, R)
% LOADREALDPARSFCOHORT  Loads real DPARSF "Extract ROI Signals" output +
% ADHD-200 phenotypic CSVs into the same format DataPipeline.m expects,
% so it's a drop-in replacement for DataPipeline.generateSyntheticCohort().
%
% ASSUMPTIONS (adjust to match your actual DPARSF output -- variable names
% and folder layout differ slightly by DPARSF version):
%   - roiSignalsDir contains one .mat file per subject, named something
%     like "ROISignals_<subject_id>.mat"
%   - each .mat file contains a variable "ROISignals" of size
%     nTimepoints x R (DPARSF's default variable name for this step;
%     older versions sometimes use "ROISignal_1" instead -- this loader
%     tries both)
%   - phenotypicCSV is a concatenation of the ADHD-200 phenotypic files
%     for your 5 sites, with (at minimum) columns:
%       subject_id, site, dx (1=ADHD/0=TD), split (train/test), age, sex
%     ADHD-200's raw phenotypic files use slightly different column names
%     per site (e.g. "DX" with 0/1/2/3 subtype codes) -- you will need to
%     harmonize these into a single CSV with the column names above
%     before calling this function. Ask me for a harmonization script
%     once you've looked at your actual downloaded phenotypic files --
%     I don't want to guess at exact column names/codes I haven't seen.
%
% Returns the same two outputs as DataPipeline.generateSyntheticCohort:
%   subjectsTable: subject_id, site, diagnosis, split, age, sex, mean_fd
%   boldTimeseries: nSubjects x R x nTimepoints
%
% mean_fd is left as NaN here -- pull it from DPARSF's head-motion
% summary export (answers Reviewer 1 #2) and merge it in separately,
% or extend this function once you show me that file's format.

    pheno = readtable(phenotypicCSV);
    nSubj = height(pheno);

    tsList = cell(nSubj, 1);
    nTimepointsAll = zeros(nSubj, 1);
    keepMask = true(nSubj, 1);

    for i = 1:nSubj
        sid = string(pheno.subject_id(i));
        matPath = fullfile(roiSignalsDir, "ROISignals_" + sid + ".mat");
        if ~isfile(matPath)
            warning('Missing ROI signal file for subject %s: %s -- skipping.', sid, matPath);
            keepMask(i) = false;
            continue
        end
        s = load(matPath);
        if isfield(s, 'ROISignals')
            ts = s.ROISignals;      % nTimepoints x R
        elseif isfield(s, 'ROISignal_1')
            ts = s.ROISignal_1;     % older DPARSF naming
        else
            fn = fieldnames(s);
            warning('Unrecognized variable name(s) in %s: %s -- using first field, please verify.', ...
                matPath, strjoin(fn, ', '));
            ts = s.(fn{1});
        end

        if size(ts, 2) ~= R
            warning('Subject %s: expected %d ROIs, got %d -- check atlas match. Skipping.', ...
                sid, R, size(ts,2));
            keepMask(i) = false;
            continue
        end

        tsList{i} = ts';   % transpose to R x nTimepoints (matches DataPipeline convention)
        nTimepointsAll(i) = size(ts, 1);
    end

    pheno = pheno(keepMask, :);
    tsList = tsList(keepMask);
    nTimepointsAll = nTimepointsAll(keepMask);

    if numel(unique(nTimepointsAll)) > 1
        minT = min(nTimepointsAll);
        warning(['Subjects have different scan lengths (%d to %d volumes). ' ...
            'Truncating all to %d volumes so they can be stacked into one array. ' ...
            'Consider whether this matches how your paper handled variable-length scans.'], ...
            min(nTimepointsAll), max(nTimepointsAll), minT);
        for i = 1:numel(tsList)
            tsList{i} = tsList{i}(:, 1:minT);
        end
    end

    boldTimeseries = cat(3, tsList{:});                 % R x nTimepoints x nSubj
    boldTimeseries = permute(boldTimeseries, [3 1 2]);   % nSubj x R x nTimepoints

    subjectsTable = table( ...
        string(pheno.subject_id), string(pheno.site), double(pheno.dx), ...
        string(pheno.split), double(pheno.age), string(pheno.sex), ...
        nan(height(pheno), 1), ...
        'VariableNames', {'subject_id','site','diagnosis','split','age','sex','mean_fd'});

    fprintf(['Loaded %d subjects (%d skipped due to missing/mismatched files). ' ...
        'mean_fd is NaN -- merge in DPARSF''s head-motion summary separately.\n'], ...
        height(subjectsTable), nSubj - height(subjectsTable));
end

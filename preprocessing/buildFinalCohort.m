function [subjectsTable, excludedLog] = buildFinalCohort(siteFiles, reorganizeLogPath, outputDir, seed)
% BUILDFINALCOHORT  Merges all 7 ADHD-200 participants.tsv files (BIDS
% format), standardizes diagnosis and QC coding, keeps only subjects with
% BOTH usable func+anat imaging data AND a known diagnosis AND passing QC,
% groups Peking_1/2/3 into one "Peking" site, and produces a stratified
% 80/20 train/test split -- fully documented and reproducible (answers
% Reviewer 1 #3/#4's request for a clear, repeatable CV/split protocol).
%
% siteFiles: struct array, one entry per file, e.g.:
%   siteFiles(1) = struct('path','H:\...\KKI_participants.tsv','site','KKI');
%   siteFiles(2) = struct('path','H:\...\NYU_participants.tsv','site','NYU');
%   siteFiles(3) = struct('path','H:\...\NeuroImage_participants.tsv','site','NeuroImage');
%   siteFiles(4) = struct('path','H:\...\OHSU_participants.tsv','site','OHSU');
%   siteFiles(5) = struct('path','H:\...\Peking1_participants.tsv','site','Peking_1');
%   siteFiles(6) = struct('path','H:\...\Peking2_participants.tsv','site','Peking_2');
%   siteFiles(7) = struct('path','H:\...\Peking3_participants.tsv','site','Peking_3');
%
% reorganizeLogPath: path to reorganize_log.csv from reorganizeBIDSforDPARSF
% outputDir: where to save the final subjectsTable + exclusion log
% seed: random seed for the train/test split (default 42, for reproducibility)
%
% Returns:
%   subjectsTable: subject_id, site, diagnosis, split, age, sex, mean_fd
%                  (mean_fd left NaN -- merge in DPARSF's motion summary separately)
%   excludedLog: every subject NOT included, with the reason why

    if nargin < 4, seed = 42; end
    rng(seed);

    % ---- Load and tag each site's file ----
    tables = cell(numel(siteFiles), 1);
    for i = 1:numel(siteFiles)
        t = readtable(siteFiles(i).path, 'FileType', 'text', 'Delimiter', '\t', ...
            'VariableNamingRule', 'preserve');
        t = convertAllToString(t);   % avoid type clashes across sites (e.g. NYU's
                                      % numeric handedness vs other sites' text)

        % NYU and Peking_1's source TSVs (as served by the S3 bucket)
        % contain literal duplicate rows for some subjects (confirmed:
        % 41 duplicated IDs in NYU, 51 in Peking_1, zero elsewhere) --
        % this is a data artifact in the source files, not anything we
        % introduced. Deduplicate here, keeping the first occurrence.
        [~, firstIdx] = unique(t.participant_id, 'stable');
        nDropped = height(t) - numel(firstIdx);
        if nDropped > 0
            fprintf('%s: dropped %d duplicate row(s) (source file artifact, not an error).\n', ...
                siteFiles(i).site, nDropped);
        end
        t = t(firstIdx, :);

        t.site_raw = repmat(string(siteFiles(i).site), height(t), 1);
        tables{i} = t;
    end

    % ---- Union-concatenate (columns vary by site, e.g. KKI has 11, Peking has 22) ----
    allVars = {};
    for i = 1:numel(tables)
        allVars = union(allVars, tables{i}.Properties.VariableNames, 'stable');
    end
    for i = 1:numel(tables)
        missing = setdiff(allVars, tables{i}.Properties.VariableNames);
        for m = 1:numel(missing)
            % text columns get <missing> string, this works generically
            % since we cast everything to string/categorical downstream
            tables{i}.(missing{m}) = repmat("", height(tables{i}), 1);
        end
        tables{i} = tables{i}(:, allVars);
    end
    pheno = vertcat(tables{:});

    % ---- Group Peking_1/2/3 -> "Peking" (matches your Table 1) ----
    pheno.site = pheno.site_raw;
    isPeking = startsWith(pheno.site_raw, 'Peking', 'IgnoreCase', true);
    pheno.site(isPeking) = "Peking";

    % ---- Standardize diagnosis: text -> binary (1=ADHD, 0=TD, NaN=unknown) ----
    dxText = lower(string(pheno.dx));
    pheno.diagnosis = nan(height(pheno), 1);
    pheno.diagnosis(contains(dxText, 'typically developing')) = 0;
    pheno.diagnosis(contains(dxText, 'adhd')) = 1;
    % anything else (blank, "pending", other codes) stays NaN -> excluded

    % ---- Standardize QC: "Pass" = usable; "N/A", "-999", blank = not usable ----
    pheno.qc_rest_1_pass = strcmpi(strtrim(string(pheno.qc_rest_1)), 'Pass');
    if ismember('qc_anatomical_1', pheno.Properties.VariableNames)
        pheno.qc_anat_1_pass = strcmpi(strtrim(string(pheno.qc_anatomical_1)), 'Pass');
    else
        pheno.qc_anat_1_pass = false(height(pheno), 1);
    end

    % ---- Standardize subject ID + age/sex for output ----
    pheno.subject_id_num = extractNumericID(pheno.participant_id);
    pheno.age_std = double(pheno.age);
    sexRaw = lower(string(pheno.gender));
    pheno.sex_std = repmat("", height(pheno), 1);
    pheno.sex_std(startsWith(sexRaw, 'm')) = "M";
    pheno.sex_std(startsWith(sexRaw, 'f')) = "F";

    % ---- Cross-reference against actually-downloaded imaging data ----
    reorg = readtable(reorganizeLogPath);
    reorg.numeric_id = extractNumericID(reorg.subject_id);
    % reorg.site here is the RAW site folder name (e.g. "Peking_1"), exactly
    % what reorganizeBIDSforDPARSF used to build each subject's actual
    % FunRaw/T1Raw folder name ("<site>_<subject_id>") -- reconstruct that
    % here so downstream matching uses the REAL folder name, not a guessed
    % one (a bare "sub-XXXXXXX" reconstructed from the numeric ID would NOT
    % match the real folders, which are site-prefixed and zero-padded as
    % originally downloaded).
    reorg.folder_id = string(reorg.site) + "_" + string(reorg.subject_id);
    reorg.site_group = groupSiteNameFromLog(reorg.site);

    [tf, loc] = ismember(pheno.subject_id_num, reorg.numeric_id);
    pheno.has_imaging = tf;
    pheno.func_found = false(height(pheno), 1);
    pheno.anat_found = false(height(pheno), 1);
    pheno.subject_id_folder = repmat("", height(pheno), 1);
    pheno.func_found(tf) = toLogical(reorg.func_found(loc(tf)));
    pheno.anat_found(tf) = toLogical(reorg.anat_found(loc(tf)));
    pheno.subject_id_folder(tf) = reorg.folder_id(loc(tf));

    % ---- Apply inclusion criteria, logging every exclusion with a reason ----
    reasons = repmat("included", height(pheno), 1);
    reasons(isnan(pheno.diagnosis)) = "unknown/missing diagnosis";
    reasons(~pheno.has_imaging & reasons == "included") = "no matching downloaded imaging folder";
    reasons(pheno.has_imaging & ~pheno.func_found & reasons == "included") = "functional scan not downloaded/found";
    reasons(pheno.has_imaging & ~pheno.anat_found & reasons == "included") = "anatomical scan not downloaded/found";
    reasons(~pheno.qc_rest_1_pass & reasons == "included") = "failed QC_Rest_1";
    reasons(~pheno.qc_anat_1_pass & reasons == "included") = "failed QC_Anatomical_1";

    included = reasons == "included";

    fprintf('=== Cohort filtering summary ===\n');
    fprintf('Total phenotypic records: %d\n', height(pheno));
    fprintf('Included: %d\n', sum(included));
    fprintf('Excluded: %d\n\n', sum(~included));
    [reasonCounts, reasonNames] = groupcounts(reasons(~included));
    for i = 1:numel(reasonNames)
        fprintf('  %s: %d\n', reasonNames(i), reasonCounts(i));
    end

    excludedLog = table(pheno.subject_id_num(~included), pheno.site(~included), ...
        reasons(~included), 'VariableNames', {'subject_id_num','site','reason'});

    % ---- Build the included cohort ----
    keep = pheno(included, :);
    subject_id = keep.subject_id_folder;   % REAL folder name, e.g. "Peking_1_sub-0010016"

    % ---- Stratified 80/20 train/test split, stratified by site x diagnosis ----
    split = repmat("train", height(keep), 1);
    grouping = keep.site + "_" + string(keep.diagnosis);
    uniqueGroups = unique(grouping);
    for g = 1:numel(uniqueGroups)
        idx = find(grouping == uniqueGroups(g));
        idx = idx(randperm(numel(idx)));   % shuffle within group (uses seeded rng)
        nTest = round(0.2 * numel(idx));
        testIdx = idx(1:nTest);
        split(testIdx) = "test";
    end

    subjectsTable = table(subject_id, keep.site, keep.diagnosis, split, ...
        keep.age_std, keep.sex_std, nan(height(keep), 1), ...
        'VariableNames', {'subject_id','site','diagnosis','split','age','sex','mean_fd'});

    fprintf('\n=== Final cohort ===\n');
    disp(groupcounts(subjectsTable, {'split','site','diagnosis'}));

    if nargin >= 3 && ~isempty(outputDir)
        if ~exist(outputDir, 'dir'), mkdir(outputDir); end
        writetable(subjectsTable, fullfile(outputDir, 'final_subjects_table.csv'));
        writetable(excludedLog, fullfile(outputDir, 'excluded_subjects_log.csv'));
        fprintf('\nSaved final_subjects_table.csv and excluded_subjects_log.csv to %s\n', outputDir);
    end
end


function ids = extractNumericID(rawCol)
    if isnumeric(rawCol)
        ids = double(rawCol);
        return
    end
    rawCol = string(rawCol);
    ids = nan(numel(rawCol), 1);
    for i = 1:numel(rawCol)
        digits = regexp(rawCol(i), '\d+', 'match');
        if ~isempty(digits)
            ids(i) = str2double(digits{end});
        end
    end
end


function g = groupSiteNameFromLog(siteCol)
    siteCol = string(siteCol);
    g = siteCol;
    isPeking = startsWith(siteCol, 'Peking', 'IgnoreCase', true);
    g(isPeking) = "Peking";
end


function out = toLogical(col)
    % Robust true/false conversion regardless of whether readtable parsed
    % the CSV's true/false text as logical, string, or cell already.
    if islogical(col)
        out = col;
    elseif isnumeric(col)
        out = col ~= 0;
    else
        out = strcmpi(strtrim(string(col)), 'true') | strcmpi(strtrim(string(col)), '1');
    end
end


function t = convertAllToString(t)
    % Casts every column to string type, regardless of whether readtable
    % inferred it as numeric, cell-of-char, or categorical. This avoids
    % vertcat type-mismatch errors when the SAME column (e.g. handedness)
    % is text at some sites and numeric at others. All downstream parsing
    % (str2double via double(), lower(), strcmpi(), regexp for IDs) works
    % fine directly on string-typed columns, so nothing else needs to change.
    vars = t.Properties.VariableNames;
    for v = 1:numel(vars)
        col = t.(vars{v});
        if ~isstring(col)
            t.(vars{v}) = string(col);
        end
    end
end

function mergedT = phenotypicInspect(phenoCSVPaths, reorganizeLogPath, outputDir)
% PHENOTYPICINSPECT  Merges all phenotypic CSVs, cross-references against
% which subjects actually have downloaded func+anat data (from
% reorganizeBIDSforDPARSF's log), and PRINTS value distributions for DX
% and QC columns. Does NOT exclude anyone -- this is inspection only, so
% we can decide the real inclusion/exclusion codes from real data instead
% of guessing at ADHD-200's site-specific coding conventions.
%
% phenoCSVPaths: cell array of your 7 phenotypic CSV file paths
% reorganizeLogPath: path to reorganize_log.csv from reorganizeBIDSforDPARSF
% outputDir: where to save the merged table for inspection

    if ischar(phenoCSVPaths), phenoCSVPaths = {phenoCSVPaths}; end

    % ---- Load and union-concatenate all phenotypic CSVs (columns can
    % differ slightly by site; missing columns filled with NaN/missing) ----
    tables = cell(numel(phenoCSVPaths), 1);
    for i = 1:numel(phenoCSVPaths)
        t = readtable(phenoCSVPaths{i}, 'VariableNamingRule', 'preserve');
        t.source_file = repmat(string(phenoCSVPaths{i}), height(t), 1);
        tables{i} = t;
    end

    allVars = {};
    for i = 1:numel(tables)
        allVars = union(allVars, tables{i}.Properties.VariableNames, 'stable');
    end
    for i = 1:numel(tables)
        missing = setdiff(allVars, tables{i}.Properties.VariableNames);
        for m = 1:numel(missing)
            tables{i}.(missing{m}) = nan(height(tables{i}), 1);
        end
        tables{i} = tables{i}(:, allVars);   % consistent column order
    end
    pheno = vertcat(tables{:});

    % ---- Derive a numeric subject ID for matching against folder names ----
    scanDirCol = findColumn(pheno, {'ScanDir ID', 'ScanDirID', 'ScanDir_ID'});
    pheno.numeric_id = extractNumericID(pheno.(scanDirCol));

    % ---- Load the reorganize log and derive matching numeric IDs ----
    reorg = readtable(reorganizeLogPath);
    reorg.numeric_id = extractNumericID(reorg.subject_id);
    reorg.site_group = groupSiteName(reorg.site);

    % ---- Merge on numeric ID ----
    [tf, loc] = ismember(pheno.numeric_id, reorg.numeric_id);
    pheno.has_imaging_data = tf;
    pheno.func_found = false(height(pheno), 1);
    pheno.anat_found = false(height(pheno), 1);
    pheno.folder_status = repmat("not downloaded", height(pheno), 1);
    pheno.site_group = repmat("", height(pheno), 1);
    pheno.func_found(tf) = reorg.func_found(loc(tf));
    pheno.anat_found(tf) = reorg.anat_found(loc(tf));
    pheno.folder_status(tf) = string(reorg.status(loc(tf)));
    pheno.site_group(tf) = string(reorg.site_group(loc(tf)));

    fprintf('=== Phenotypic subjects: %d total ===\n', height(pheno));
    fprintf('Matched to downloaded imaging data: %d\n', sum(pheno.has_imaging_data));
    fprintf('NOT matched (in phenotypic file but no imaging folder found): %d\n\n', ...
        sum(~pheno.has_imaging_data));

    % ---- Report value distributions for the columns that matter ----
    dxCol = findColumn(pheno, {'DX'});
    reportValueCounts(pheno.(dxCol), 'DX (diagnosis code)');

    secDxCol = findColumn(pheno, {'Secondary Dx ', 'Secondary Dx', 'SecondaryDx'}, false);
    if ~isempty(secDxCol)
        reportValueCounts(pheno.(secDxCol), 'Secondary Dx');
    end

    for q = 1:4
        col = findColumn(pheno, {sprintf('QC_Rest_%d', q)}, false);
        if ~isempty(col)
            reportValueCounts(pheno.(col), sprintf('QC_Rest_%d', q));
        end
    end
    for q = 1:2
        col = findColumn(pheno, {sprintf('QC_Anatomical_%d', q)}, false);
        if ~isempty(col)
            reportValueCounts(pheno.(col), sprintf('QC_Anatomical_%d', q));
        end
    end

    medCol = findColumn(pheno, {'Med Status', 'MedStatus'}, false);
    if ~isempty(medCol)
        reportValueCounts(pheno.(medCol), 'Med Status');
    end

    fprintf('\n=== By site_group (only matched-to-imaging subjects) ===\n');
    matched = pheno(pheno.has_imaging_data, :);
    disp(groupcounts(matched, {'site_group', dxCol}));

    if nargin >= 3 && ~isempty(outputDir)
        if ~exist(outputDir, 'dir'), mkdir(outputDir); end
        outPath = fullfile(outputDir, 'phenotypic_merged_inspect.csv');
        writetable(pheno, outPath);
        fprintf('\nFull merged table saved to: %s\n', outPath);
    end

    mergedT = pheno;
end


function col = findColumn(t, candidates, required)
    if nargin < 3, required = true; end
    col = '';
    for i = 1:numel(candidates)
        if ismember(candidates{i}, t.Properties.VariableNames)
            col = candidates{i};
            return
        end
    end
    if required
        error('None of these expected columns found: %s\nActual columns: %s', ...
            strjoin(candidates, ', '), strjoin(t.Properties.VariableNames, ', '));
    end
end


function ids = extractNumericID(rawCol)
    % Handles numeric columns, string "0010016", or "sub-0010016" formats
    if isnumeric(rawCol)
        ids = double(rawCol);
        return
    end
    rawCol = string(rawCol);
    ids = nan(numel(rawCol), 1);
    for i = 1:numel(rawCol)
        digits = regexp(rawCol(i), '\d+', 'match');
        if ~isempty(digits)
            ids(i) = str2double(digits{end});   % last digit run (handles "sub-0010016")
        end
    end
end


function g = groupSiteName(siteCol)
    % Collapses Peking_1/Peking_2/Peking_3 -> "Peking"; leaves others as-is
    siteCol = string(siteCol);
    g = siteCol;
    isPeking = startsWith(siteCol, 'Peking', 'IgnoreCase', true);
    g(isPeking) = "Peking";
end


function reportValueCounts(col, label)
    fprintf('--- %s ---\n', label);
    if isnumeric(col)
        u = unique(col(~isnan(col)));
        for i = 1:numel(u)
            fprintf('  %g : %d\n', u(i), sum(col == u(i)));
        end
        fprintf('  NaN/missing : %d\n', sum(isnan(col)));
    else
        col = string(col);
        [u, ~, ic] = unique(col);
        counts = accumarray(ic, 1);
        for i = 1:numel(u)
            fprintf('  "%s" : %d\n', u(i), counts(i));
        end
    end
    fprintf('\n');
end

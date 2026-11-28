function run_preprocessing(rootDir, srcDir, cohortCSV, subset, worker, nWorkers)
% RUN_PREPROCESSING  Preprocessing and ROI extraction for every eligible participant.
%
%   run_preprocessing('D:\ADHD200_proc', 'D:\ADHD200_input', ...
%             'D:\ADHD200_repo\data\participants.csv')
%   run_preprocessing(..., 'pilot')     % 10 participants first (see below)
%   run_preprocessing(..., {'KKI_sub-1018959', ...})   % any list
%   run_preprocessing(..., 'all', k, n)   % worker k of n: run n MATLAB windows, each with
%                                 % its own work folder (work_k) and log, k = 1..n
%
% rootDir    output folder (created): work\, subjects\, preprocessing logs
% srcDir     holds FunRaw\<id> and T1Raw\<id> as uncompressed .nii (see setup/)
% cohortCSV  data/participants.csv: every eligible participant is processed;
%            the motion exclusion rule is applied afterwards in Python.
%
% Resumable: participants with a finished entry in preprocessing_log.csv are skipped, so
% you can stop (Ctrl+C) and restart at any time. Nothing outside rootDir is
% modified or deleted. Needs DPABI/DPARSF and SPM12 on the MATLAB path, and
% rWholeBrain230.nii in rootDir.

    if nargin < 4, subset = 'all'; end
    if nargin < 6, worker = 1; nWorkers = 1; end
    % SPM12 and DPABI/DPARSF must be on the path
    if exist('spm', 'file') ~= 2
        error('Add SPM12 and DPABI/DPARSF to the MATLAB path first.');
    end
    if exist('spm', 'file') ~= 2 || exist('DPARSFA_run', 'file') ~= 2
        error('SPM12 or DPARSF not found. Add them to the MATLAB path first.');
    end
    spm('defaults', 'fmri'); spm_get_defaults('cmdline', true);
    fprintf('SPM: %s\nDPARSF: %s\n', which('spm'), which('DPARSFA_run'));
    workDir = fullfile(rootDir, 'work');
    if nWorkers > 1, workDir = sprintf('%s_%d', workDir, worker); end
    outDir = fullfile(rootDir, 'subjects');
    if ~exist(workDir, 'dir'), mkdir(workDir); end
    if ~exist(outDir, 'dir'), mkdir(outDir); end
    atlas = fullfile(rootDir, 'rWholeBrain230.nii');
    if ~isfile(atlas), error('Put rWholeBrain230.nii in %s first.', rootDir); end
    ST = slice_timing(rootDir);

    C = readtable(cohortCSV, 'Delimiter', ',');
    ids = C.subject_id; if ~iscell(ids), ids = cellstr(string(ids)); end
    if ischar(subset) && strcmpi(subset, 'pilot')
        % scans that test every special case: NeuroIMAGE (normalisation), KKI
        % (sequential slices), OHSU and Peking_3 (even slice counts), NYU, Peking_1
        pilot = {'NeuroIMAGE_sub-2574674', 'NeuroIMAGE_sub-3322144', 'NeuroIMAGE_sub-2961243', ...
                 'NeuroIMAGE_sub-1017176', 'KKI_sub-1018959', 'KKI_sub-2371032', ...
                 'OHSU_sub-0023000', 'Peking_3_sub-1050345', 'NYU_sub-0010001', 'Peking_1_sub-1038415'};
        ids = pilot(ismember(pilot, ids));
    elseif iscell(subset)
        ids = subset(:)';
    end

    ids = ids(worker:nWorkers:end);
    logFile = fullfile(rootDir, 'preprocessing_log.csv');
    if nWorkers > 1, logFile = fullfile(rootDir, sprintf('preprocessing_log_w%d.csv', worker)); end
    done = {};
    for lf = dir(fullfile(rootDir, 'preprocessing_log*.csv'))'
        L = readtable(fullfile(lf.folder, lf.name), 'Delimiter', ',', 'TextType', 'char');
        if isempty(L), continue, end
        L.normMode = cellstr(string(L.normMode));
        keep = startsWith(L.status, 'ok') & ~strcmp(L.normMode, 'dartel');  % single-subject DARTEL runs are redone
        done = [done; L.subject(keep)]; %#ok<AGROW>
    end
    todo = setdiff(ids, done, 'stable');
    fprintf('%d participants to process (%d already done)\n', numel(todo), numel(ids) - numel(todo));

    for i = 1:numel(todo)
        freeGB = freeSpaceGB(rootDir);
        if freeGB < 15                      % stop instead of failing through the list
            fprintf('STOPPED: only %.1f GB free on the output drive (need 15). Free space and rerun.\n', freeGB);
            return
        end
        R = process_subject(todo{i}, srcDir, workDir, atlas, ST, outDir);
        appendRow(logFile, R);
        fprintf('[%d/%d] %-26s %-22s norm=%-6s empty=%g/%g  %.1f min %s\n', i, numel(todo), R.subject, ...
            R.status, R.normMode, R.emptyROIs_noGSR, R.emptyROIs_GSR, R.minutes, R.message);
    end
    fprintf('Finished. Log: %s\n', logFile);
end


function appendRow(logFile, R)
    T = struct2table(R, 'AsArray', true);
    if isfile(logFile)
        writetable(T, logFile, 'WriteMode', 'append', 'WriteVariableNames', false);
    else
        writetable(T, logFile);
    end
end


function gb = freeSpaceGB(p)
% Free space on the drive holding p (Windows, no Java needed); Inf if unknown.
    gb = Inf;
    try
        [st, out] = system(sprintf('powershell -NoProfile -Command "(Get-PSDrive %s).Free"', p(1)));
        v = str2double(strtrim(out));
        if st == 0 && isfinite(v), gb = v / 1e9; end
    catch
    end
end

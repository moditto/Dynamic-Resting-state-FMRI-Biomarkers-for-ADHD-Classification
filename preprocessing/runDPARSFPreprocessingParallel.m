function runDPARSFPreprocessingParallel(finalSubjectsCSV, workingDir, atlasPath, splitType, numWorkers, chunkSize, scratchDriveLetter)
% RUNDPARSFPREPROCESSINGPARALLEL  Parallel version of
% runDPARSFPreprocessing, processing multiple subjects simultaneously via
% parfor. Uses the SAME per-subject logic (processOneSubjectDPARSF) as
% the serial version, so behavior/robustness is identical -- just faster.
%
% Processes subjects in CHUNKS (not one giant parfor over everyone),
% because:
%   1. parfor cannot break() out early -- chunking lets us check disk
%      space and save the log between chunks, so an interruption only
%      costs at most one chunk's worth of reprocessing, not the whole run.
%   2. Easier to monitor progress and catch systemic issues early.
%
% numWorkers: how many subjects to process simultaneously. Start
%   conservative -- each SPM/DPARSF worker can use several GB of RAM
%   during segmentation/DARTEL.
% chunkSize: how many subjects per chunk before checkpointing (default:
%   numWorkers * 2).
% scratchDriveLetter: which drive to check for free space -- IMPORTANT if
%   you've set up junctions redirecting the large intermediate folders to
%   a different physical drive than workingDir itself (e.g. workingDir on
%   E:\ but FunImg/T1Img/etc junctioned to C:\DPARSF_Scratch). Checking
%   the wrong drive means the safety check is meaningless. Defaults to
%   workingDir's own drive if not specified, but pass the REAL scratch
%   drive explicitly if you're using junctions (e.g. 'C:\').

    if nargin < 5, numWorkers = 4; end
    if nargin < 6, chunkSize = numWorkers * 2; end
    if nargin < 7, scratchDriveLetter = ''; end

    subjects = readtable(finalSubjectsCSV);
    subjects = subjects(strcmpi(subjects.split, splitType), :);
    subjectIDs = subjects.subject_id;

    fprintf('%s split: %d subjects total.\n', splitType, numel(subjectIDs));
    fprintf('Parallel mode: %d workers, chunk size %d.\n', numWorkers, chunkSize);

    % ---- Resume support (identical logic to the serial version) ----
    logDir = fullfile(workingDir, 'preprocessing_logs');
    logPath = fullfile(logDir, sprintf('preprocessing_log_%s.csv', splitType));
    if ~exist(logDir, 'dir'), mkdir(logDir); end
    results = struct('subject', {}, 'status', {}, 'message', {});
    alreadyDone = {};
    if exist(logPath, 'file')
        try
            priorLog = readtable(logPath);
            expectedCols = {'subject', 'status', 'message'};
            if ~all(ismember(expectedCols, priorLog.Properties.VariableNames))
                error('Log file missing expected columns. Found: %s', ...
                    strjoin(priorLog.Properties.VariableNames, ', '));
            end
            okMask = strcmp(priorLog.status, 'ok');
            alreadyDone = priorLog.subject(okMask);
            for r = 1:height(priorLog)
                results(end+1) = struct('subject', priorLog.subject{r}, ...
                    'status', priorLog.status{r}, 'message', priorLog.message{r}); %#ok<AGROW>
            end
            fprintf('Resuming: found %d already-completed subjects, skipping them.\n', numel(alreadyDone));
            subjectIDs = subjectIDs(~ismember(subjectIDs, alreadyDone));
            fprintf('%d subjects remaining to process.\n', numel(subjectIDs));
        catch ME_resume
            fprintf('WARNING: could not use prior log for resume (%s). Starting fresh.\n', ME_resume.message);
            backupLogPath = strrep(logPath, '.csv', sprintf('_unreadable_%s.csv', datestr(now, 'yyyymmdd_HHMMSS')));
            try, copyfile(logPath, backupLogPath); catch, end
        end
    end

    if isempty(subjectIDs)
        fprintf('Nothing to do -- all subjects already completed.\n');
        return
    end

    % ---- Start the parallel pool ----
    poolobj = gcp('nocreate');
    if ~isempty(poolobj) && poolobj.NumWorkers ~= numWorkers
        delete(poolobj);
        poolobj = [];
    end
    if isempty(poolobj)
        fprintf('Starting parallel pool with %d workers...\n', numWorkers);
        parpool(numWorkers);
    end

    % ---- Process in chunks ----
    nChunks = ceil(numel(subjectIDs) / chunkSize);
    for c = 1:nChunks
        startIdx = (c-1)*chunkSize + 1;
        endIdx = min(c*chunkSize, numel(subjectIDs));
        chunkIDs = subjectIDs(startIdx:endIdx);

        fprintf('\n=== Chunk %d/%d: subjects %d-%d of %d ===\n', ...
            c, nChunks, startIdx, endIdx, numel(subjectIDs));

        % Disk-space check between chunks (can't check mid-chunk with parfor).
        % Checks scratchDriveLetter if provided (important when junctions
        % redirect the heavy writes elsewhere), otherwise falls back to
        % workingDir's own drive.
        if ~isempty(scratchDriveLetter)
            driveLetter = scratchDriveLetter;
        else
            driveMatch = regexp(workingDir, '^[A-Za-z]:\\', 'match', 'once');
            driveLetter = driveMatch;
            if isempty(driveLetter), driveLetter = workingDir; end
        end
        try
            jf = java.io.File(driveLetter);
            freeGB = jf.getFreeSpace() / 1e9;
            fprintf('Free space on %s: %.1f GB\n', driveLetter, freeGB);
            % ~5GB/subject observed in practice (not the earlier, more
            % conservative 15GB estimate) -- threshold set at 8GB/worker
            % as a reasonable safety margin above that.
            if freeGB < 8 * numWorkers
                fprintf(['\n*** STOPPING: only %.1f GB free on %s -- below the safety threshold ' ...
                    'for %d parallel workers. ***\nProgress is saved. Free up space and rerun; ' ...
                    'resume logic will pick up here.\n'], freeGB, driveLetter, numWorkers);
                break
            end
        catch ME_disk
            fprintf('WARNING: disk space check failed: %s\n', ME_disk.message);
        end

        chunkResults(1:numel(chunkIDs)) = struct('subject', '', 'status', '', 'message', '');
        parfor k = 1:numel(chunkIDs)
            chunkResults(k) = processOneSubjectDPARSF(chunkIDs{k}, workingDir, atlasPath, splitType);
        end

        for k = 1:numel(chunkResults)
            results(end+1) = chunkResults(k); %#ok<AGROW>
            fprintf('  %s -> %s%s\n', chunkResults(k).subject, chunkResults(k).status, ...
                ternary(isempty(chunkResults(k).message), '', [': ' chunkResults(k).message]));
        end

        % Checkpoint: save the log after every chunk
        resultsT = struct2table(results);
        writetable(resultsT, logPath);
        clear chunkResults
    end

    nOK = sum(strcmp({results.status}, 'ok'));
    nNoRoi = sum(strcmp({results.status}, 'ok_no_roi'));
    nFailed = sum(strcmp({results.status}, 'FAILED'));
    fprintf('\n=== %s split: %d ok, %d ok-no-roi, %d FAILED ===\n', splitType, nOK, nNoRoi, nFailed);
    fprintf('Full log: %s\n', logPath);
end


function out = ternary(cond, a, b)
    if cond, out = a; else, out = b; end
end

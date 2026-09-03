function runDPARSFPreprocessing(finalSubjectsCSV, workingDir, atlasPath, splitType, testOneSubjectOnly)
% RUNDPARSFPREPROCESSING  Scripted (non-GUI) DPARSFA run, bypassing every
% GUI dialog that's broken on you so far. Preprocesses + extracts
% Schaefer-200 ROI signals in one pass for either the train or test split
% (call this function twice, once per split, since RemoveFirstTimePoints
% differs between them per your Methods).
%
% finalSubjectsCSV: path to final_subjects_table.csv (from buildFinalCohort)
% workingDir: your FILTERED working directory (from buildFilteredInputFolders)
%             -- must directly contain FunRaw/ and T1Raw/ subfolders
% atlasPath: path to your unzipped Schaefer2018_200Parcels...nii file
% splitType: 'train' or 'test'
% testOneSubjectOnly: true (default) runs just the first subject as a
%             sanity check before you commit to the full batch. Set false
%             once that single-subject run looks right.

    if nargin < 5, testOneSubjectOnly = true; end

    subjects = readtable(finalSubjectsCSV);
    subjects = subjects(strcmpi(subjects.split, splitType), :);
    subjectIDs = subjects.subject_id;

    fprintf('%s split: %d subjects total.\n', splitType, numel(subjectIDs));

    % Force SPM into fully non-interactive command-line mode -- a more
    % robust guarantee against popup dialogs (e.g. "no co* T1 image
    % found") than relying on DPARSF's own IsAllowGUI flag alone, which
    % may not cover every dialog raised by the underlying SPM batch jobs.
    spm('defaults', 'fmri');
    spm_get_defaults('cmdline', true);

    % Prevent MATLAB from auto-starting a parallel pool. DPARSF has its
    % own internal parfor loop; on a machine WITHOUT Parallel Computing
    % Toolbox that silently runs serially, but WITH the toolbox installed
    % (as on this machine), the same unchanged DPARSF code will
    % automatically spin up a real parallel pool -- even when we only
    % ever pass it one subject at a time -- risking the same nested-
    % parallel instability we saw when using parfor directly. Disabling
    % auto-create forces DPARSF's internal parfor to fall back to serial,
    % matching the stable behavior from the machine without the toolbox.
    try
        ps = parallel.Settings;
        ps.Pool.AutoCreate = false;
    catch
        % Parallel Computing Toolbox not installed -- nothing to disable,
        % parfor already runs serially by default in that case anyway.
    end

    % Pre-create our OWN parallel pool with a very long idle timeout,
    % BEFORE DPARSF's internal code gets a chance to create one with the
    % default ~30min timeout. IdleTimeout is a property of the POOL
    % object (set at parpool() creation time), NOT the cluster object --
    % an earlier attempt to set it via parcluster(...).IdleTimeout failed
    % silently (wrong object type), which is why the mass-failure cascade
    % kept happening even after that "fix". If DPARSF's code later checks
    % gcp('nocreate') and finds this pool already running, it will reuse
    % it instead of creating a fresh one with the short default.
    try
        existingPool = gcp('nocreate');
        if isempty(existingPool)
            fprintf('Pre-creating parallel pool with extended IdleTimeout...\n');
            parpool('Processes', 1, 'IdleTimeout', 10000);
        elseif existingPool.IdleTimeout < 10000
            delete(existingPool);
            parpool('Processes', 1, 'IdleTimeout', 10000);
        end
    catch ME_pool
        fprintf('WARNING: could not pre-create parallel pool with extended timeout: %s\n', ME_pool.message);
    end

    if testOneSubjectOnly
        subjectIDs = subjectIDs(1);
        fprintf('TEST MODE: running only 1 subject (%s) as a sanity check.\n', subjectIDs{1});
        fprintf('Once you confirm this works, call again with testOneSubjectOnly=false.\n\n');
    end

    % ---- Resume support: skip subjects already marked 'ok' in a prior
    % run's log, so restarting after a crash/disk-full/interruption
    % doesn't waste ~30 min/subject reprocessing completed work. ----
    logDir = fullfile(workingDir, 'preprocessing_logs');
    logPath = fullfile(logDir, sprintf('preprocessing_log_%s.csv', splitType));
    results = struct('subject', {}, 'status', {}, 'message', {});
    alreadyDone = {};
    if exist(logPath, 'file') && ~testOneSubjectOnly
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
            fprintf('Resuming: found %d already-completed subjects in prior log, skipping them.\n', ...
                numel(alreadyDone));
            subjectIDs = subjectIDs(~ismember(subjectIDs, alreadyDone));
            fprintf('%d subjects remaining to process.\n', numel(subjectIDs));
        catch ME_resume
            fprintf(['WARNING: could not use prior log for resume (%s).\n' ...
                'Starting fresh -- if subjects were already genuinely completed, they\n' ...
                'will be reprocessed (wastes time but does not corrupt anything;\n' ...
                'DPARSFA_run will just redo work). The old log has been preserved at:\n' ...
                '  %s\nunder a backup name, in case you want to inspect it.\n'], ...
                ME_resume.message, logPath);
            backupLogPath = strrep(logPath, '.csv', sprintf('_unreadable_%s.csv', datestr(now, 'yyyymmdd_HHMMSS')));
            try
                copyfile(logPath, backupLogPath);
            catch
                % if even the backup copy fails, don't let that block anything further
            end
        end
    end

    % Shut down any active parallel pool (only relevant if Parallel
    % Computing Toolbox is installed -- if not, parfor already runs
    % serially by default, so there's nothing to do here).
    if license('test', 'Distrib_Computing_Toolbox') && ~isempty(ver('parallel'))
        poolobj = gcp('nocreate');
        if ~isempty(poolobj)
            fprintf('Shutting down active parallel pool so errors are fully reported...\n');
            delete(poolobj);
        end
    end

    % ---- Process ONE SUBJECT AT A TIME, so a single failure (e.g. a bad
    % segmentation like we saw with KKI_sub-2371032) doesn't halt
    % everyone behind it in the queue. This is slower (each call
    % reinitializes some overhead) but essential for an unattended
    % multi-hour/day run across hundreds of subjects. ----
    if ~exist(logDir, 'dir'), mkdir(logDir); end

    for i = 1:numel(subjectIDs)
        sid = subjectIDs{i};

        % Disk-space safety check -- stop cleanly (progress is already
        % saved to the log after every prior subject) rather than risk
        % another uncontrolled disk-full crash mid-subject. Threshold is
        % conservative: needs room for ~1 subject's transient scratch
        % files (~5GB observed) plus margin.
        % Extract just the drive root (e.g. 'F:\') regardless of how
        % deeply nested workingDir is, for the free-space check.
        driveMatch = regexp(workingDir, '^[A-Za-z]:\\', 'match', 'once');
        if isempty(driveMatch)
            driveLetter = workingDir;   % fallback: non-Windows path, use as-is
        else
            driveLetter = driveMatch;
        end
        try
            jf = java.io.File(driveLetter);
            freeGB = jf.getFreeSpace() / 1e9;
            if freeGB < 10
                fprintf(['\n*** STOPPING: only %.1f GB free on %s -- below the 10GB safety ' ...
                    'threshold. ***\n' ...
                    'All progress so far is saved in the log CSV. Free up space (check for\n' ...
                    'any subject folders that failed to auto-clean -- see warnings above)\n' ...
                    'then call this function again -- already-completed subjects will be\n' ...
                    'automatically skipped via the resume logic, so you won''t lose\n' ...
                    'progress or waste time reprocessing them.\n'], ...
                    freeGB, driveLetter);
                break
            end
        catch ME_disk
            % A failure of the disk-space check ITSELF is a warning sign,
            % not something to silently ignore -- print it loudly, but
            % don't halt on the check failure alone (could be a transient
            % issue); the per-subject "not enough space" detection below
            % is the real safety net if disk space is actually the problem.
            fprintf('WARNING: disk space check itself failed: %s\n', ME_disk.message);
        end

        fprintf('\n[%d/%d] Processing %s (split=%s)...\n', i, numel(subjectIDs), sid, splitType);

        try
            Cfg = buildDPARSFCfg(workingDir, atlasPath, splitType);
            Cfg.SubjectID = {sid};

            % Read this subject's real TR directly from their functional
            % NIfTI header, bypassing DPARSF's TRInfo.tsv caching
            % mechanism (which appears to expect all subjects known
            % upfront in one batch, not compatible with our per-subject
            % looping -- was causing "subject not found in TRInfo.tsv").
            funcFiles = dir(fullfile(workingDir, 'FunRaw', sid, '*.nii*'));
            if isempty(funcFiles)
                error('no functional file found to read TR from');
            end
            srcFuncFile = fullfile(funcFiles(1).folder, funcFiles(1).name);
            tempUnzipped = '';
            if endsWith(srcFuncFile, '.gz')
                % SPM's nifti() class can't read gzipped files directly --
                % decompress to a temp file just to read the header/TR,
                % then clean up (DPARSFA_run handles its own decompression
                % separately when it actually processes the file).
                tempDir = tempname;
                mkdir(tempDir);
                gunzip(srcFuncFile, tempDir);
                [~, gzName] = fileparts(funcFiles(1).name);   % strips .gz, leaves .nii
                tempUnzipped = fullfile(tempDir, gzName);
                niiInfo = nifti(tempUnzipped);
            else
                niiInfo = nifti(srcFuncFile);
            end
            TR = niiInfo.timing.tspace;
            if ~isempty(tempUnzipped)
                delete(tempUnzipped);
                rmdir(fileparts(tempUnzipped));
            end
            if isempty(TR) || TR <= 0 || isnan(TR)
                error('Invalid TR read from header: %g', TR);
            end
            Cfg.TR = TR;

            % Pre-create FunImg/T1Img working copies. ALWAYS start fresh --
            % delete any leftover partial state from a previous FAILED
            % attempt first, rather than skipping the copy if the folder
            % already exists. Reusing a stale, possibly-incomplete copy
            % from a prior failure is the likely cause of the
            % deterministic "Index exceeds array bounds" failures seen on
            % retry -- the same subjects failing identically every time
            % is far more consistent with corrupted leftover state than
            % with a random pool-timeout race condition.
            funImgDir = fullfile(workingDir, 'FunImg');
            t1ImgDir = fullfile(workingDir, 'T1Img');
            if ~exist(funImgDir, 'dir'), mkdir(funImgDir); end
            if ~exist(t1ImgDir, 'dir'), mkdir(t1ImgDir); end
            srcFun = fullfile(workingDir, 'FunRaw', sid);
            srcT1 = fullfile(workingDir, 'T1Raw', sid);
            destFun = fullfile(funImgDir, sid);
            destT1 = fullfile(t1ImgDir, sid);
            if ~exist(srcFun, 'dir')
                error('source FunRaw folder not found: %s', srcFun);
            end
            if ~exist(srcT1, 'dir')
                error('source T1Raw folder not found: %s', srcT1);
            end
            if exist(destFun, 'dir'), rmdir(destFun, 's'); end
            mkdir(destFun);

            % Select only ONE functional run per subject, matching
            % Cfg.FunctionalSessionNumber=1. Some sites (confirmed: NYU,
            % likely OHSU) have MULTIPLE runs (run-1, run-2) per subject
            % in the raw data. Blindly copying the whole source folder
            % brings all of them into FunImg, which DPARSF's internal
            % code -- expecting exactly one file for one session -- can't
            % handle, causing the instant "Index exceeds array bounds"
            % failures seen across entire blocks of NYU/OHSU subjects.
            % SELECTION RULE (document this in your Methods/response
            % letter): when multiple runs exist, use run-1 (or the
            % lexicographically first, if naming doesn't include "run-").
            srcFuncFilesAll = dir(fullfile(srcFun, '*.nii*'));
            if isempty(srcFuncFilesAll)
                error('no functional files found in source folder: %s', srcFun);
            end
            if numel(srcFuncFilesAll) > 1
                run1Idx = find(contains({srcFuncFilesAll.name}, 'run-1'), 1);
                if ~isempty(run1Idx)
                    chosenFuncFile = srcFuncFilesAll(run1Idx);
                else
                    [~, sortIdx] = sort({srcFuncFilesAll.name});
                    chosenFuncFile = srcFuncFilesAll(sortIdx(1));
                end
                fprintf('  NOTE: %s has %d functional runs, using %s\n', ...
                    sid, numel(srcFuncFilesAll), chosenFuncFile.name);
            else
                chosenFuncFile = srcFuncFilesAll(1);
            end
            destFuncFile = fullfile(destFun, chosenFuncFile.name);
            copyfile(fullfile(chosenFuncFile.folder, chosenFuncFile.name), destFun);

            % Verify the copied file is actually visible before proceeding
            % -- guards against a filesystem race condition where
            % copyfile() into a cross-drive junction (E: -> C:) may
            % return before the destination is fully visible to an
            % immediately-following dir() scan.
            maxWaitSec = 15;
            pollInterval = 0.5;
            elapsed = 0;
            while elapsed < maxWaitSec
                dCheck = dir(fullfile(destFun, '*.nii*'));
                if ~isempty(dCheck)
                    break
                end
                pause(pollInterval);
                elapsed = elapsed + pollInterval;
            end
            if isempty(dCheck)
                error('Copied functional files not visible in %s after %d sec wait -- possible filesystem/junction issue.', destFun, maxWaitSec);
            end

            % Pre-gunzip ourselves if needed, using the same reliable
            % method as our TR-reading step, rather than relying on
            % DPARSF's own internal gunzip. DPARSF's internal logic
            % ("if length(DirImg)==1, gunzip(...), end" -- no else, no
            % error on failure) silently does nothing if its gunzip call
            % doesn't fire, then crashes later with "Index exceeds array
            % bounds" when it searches for a .nii file that was never
            % created. This has been consistently reproducible for NYU
            % and OHSU subjects, plausibly because a relative-path
            % gunzip() call behaves unreliably when the current directory
            % is reached through a cross-drive junction (E: -> C:).
            % Decompressing explicitly ourselves, with a full destination
            % path (not relying on any implicit "current directory"),
            % sidesteps this entirely -- DPARSF will find a real .nii
            % file already waiting and never need to gunzip anything.
            if endsWith(destFuncFile, '.gz')
                gunzip(destFuncFile, destFun);
                delete(destFuncFile);
                % Re-verify the decompressed .nii is visible before proceeding
                elapsed = 0;
                dCheckNii = dir(fullfile(destFun, '*.nii'));
                while elapsed < maxWaitSec && isempty(dCheckNii)
                    pause(pollInterval);
                    elapsed = elapsed + pollInterval;
                    dCheckNii = dir(fullfile(destFun, '*.nii'));
                end
                if isempty(dCheckNii)
                    error('Pre-gunzip did not produce a visible .nii file in %s after %d sec wait.', destFun, maxWaitSec);
                end
            end
            if exist(destT1, 'dir'), rmdir(destT1, 's'); end
            copyfile(srcT1, destT1);

            % Also clear any OTHER intermediate-stage folder left over
            % from a prior failed attempt, so every stage starts clean.
            otherStageFolders = {'FunImgA', 'FunImgAR', 'FunImgARC', 'FunImgARCW', ...
                'FunImgARCWF', 'FunImgARCovs', 'Masks', 'T1ImgCoreg', ...
                'T1ImgNewSegment', 'RealignParameter'};
            for osf = 1:numel(otherStageFolders)
                p = fullfile(workingDir, otherStageFolders{osf}, sid);
                if exist(p, 'dir')
                    try
                        rmdir(p, 's');
                    catch
                        % file lock -- best effort, not fatal
                    end
                end
            end

            % DIAGNOSTIC: print exactly what's in FunImg right before
            % handoff to DPARSFA_run, since three targeted fixes have had
            % zero effect on this failure and we need unambiguous ground
            % truth rather than further inference.
            fprintf('  [DIAGNOSTIC] Contents of %s immediately before DPARSFA_run:\n', destFun);
            dDebug = dir(destFun);
            for iDebug = 1:numel(dDebug)
                if ~ismember(dDebug(iDebug).name, {'.','..'})
                    fprintf('    %s (%d bytes)\n', dDebug(iDebug).name, dDebug(iDebug).bytes);
                end
            end

            [Error] = DPARSFA_run(Cfg); %#ok<NASGU>

            % Immediately extract ROI signals for this subject, before
            % cleaning up -- this is the only reason we needed the large
            % intermediate folders in the first place.
            finalDataDir = fullfile(workingDir, 'FunImgARCWF', sid);
            niiFiles = dir(fullfile(finalDataDir, '*.nii'));
            roiOK = false;
            essentialDir = fullfile(workingDir, 'EssentialOutputs', sid);
            if ~isempty(niiFiles)
                inputPath = fullfile(niiFiles(1).folder, niiFiles(1).name);
                if ~exist(essentialDir, 'dir'), mkdir(essentialDir); end
                outputName = fullfile(essentialDir, sid);   % y_ExtractROISignal adds its own "ROISignals_" prefix automatically
                try
                    y_ExtractROISignal(inputPath, {atlasPath}, outputName, '', 1);
                    roiOK = exist([outputName '.mat'], 'file') > 0 || ...
                            exist(fullfile(essentialDir, ['ROISignals_' sid '.mat']), 'file') > 0;
                catch ME_roi
                    fprintf('  ROI extraction failed for %s: %s\n', sid, ME_roi.message);
                end
            end

            % Copy the small motion-parameter file too (needed for your
            % >3mm/>3deg exclusion threshold), before deleting RealignParameter
            rpFiles = dir(fullfile(workingDir, 'RealignParameter', sid, 'rp_*.txt'));
            if ~isempty(rpFiles)
                if ~exist(essentialDir, 'dir'), mkdir(essentialDir); end
                copyfile(fullfile(rpFiles(1).folder, rpFiles(1).name), essentialDir);
            end

            if roiOK
                results(end+1) = struct('subject', sid, 'status', 'ok', 'message', ''); %#ok<AGROW>
                fprintf('  -> OK (ROI signals extracted)\n');
            else
                results(end+1) = struct('subject', sid, 'status', 'ok_no_roi', ...
                    'message', 'preprocessing succeeded but ROI extraction did not'); %#ok<AGROW>
                fprintf('  -> Preprocessing OK but ROI extraction failed -- check EssentialOutputs\\%s\n', sid);
            end

            % ---- Clean up large intermediate folders for THIS subject
            % only, freeing disk space before moving to the next subject.
            % FunRaw/T1Raw (the original input data) are left untouched.
            foldersToClean = {'FunImg', 'T1Img', 'FunImgA', 'FunImgAR', 'FunImgARC', ...
                'FunImgARCW', 'FunImgARCWF', 'FunImgARCovs', 'Masks', ...
                'T1ImgCoreg', 'T1ImgNewSegment', 'RealignParameter'};
            for fc = 1:numel(foldersToClean)
                p = fullfile(workingDir, foldersToClean{fc}, sid);
                if exist(p, 'dir')
                    try
                        rmdir(p, 's');
                    catch
                        % file lock or similar -- not fatal, just leaves
                        % this one subject's scratch data on disk; note
                        % it and move on rather than halting the batch
                        fprintf('  (could not clean up %s -- leaving in place)\n', p);
                    end
                end
            end

        catch ME
            cleanMsg = sanitizeLogMessage(ME.message);
            results(end+1) = struct('subject', sid, 'status', 'FAILED', 'message', cleanMsg); %#ok<AGROW>
            fprintf('  -> FAILED: %s\n', cleanMsg);
            for si = 1:numel(ME.stack)
                fprintf('       in %s at line %d\n', ME.stack(si).name, ME.stack(si).line);
            end
            if contains(lower(ME.message), {'not enough space', 'disk full', 'no space left'})
                resultsT = struct2table(results, 'AsArray', true);
                writetable(resultsT, fullfile(logDir, sprintf('preprocessing_log_%s.csv', splitType)));
                fprintf(['\n*** STOPPING BATCH: this failure is disk-space related, not a real ' ...
                    'data problem. ***\nFree up space and rerun -- resume logic will pick up ' ...
                    'where this left off.\n']);
                return
            end
            fprintf('  Continuing to next subject...\n');
        end

        % Save the log after EVERY subject (not just at the end), so if
        % something does eventually kill the whole MATLAB session (power
        % loss, external drive disconnect -- we've had both happen this
        % session), you don't lose track of what already succeeded.
        resultsT = struct2table(results, 'AsArray', true);
        writetable(resultsT, fullfile(logDir, sprintf('preprocessing_log_%s.csv', splitType)));
    end

    nOK = sum(strcmp({results.status}, 'ok'));
    nFailed = sum(strcmp({results.status}, 'FAILED'));
    fprintf('\n=== %s split complete: %d OK, %d FAILED ===\n', splitType, nOK, nFailed);
    fprintf('Full log: %s\n', fullfile(logDir, sprintf('preprocessing_log_%s.csv', splitType)));
    if nFailed > 0
        fprintf('\nFailed subjects (excluded from further steps -- review these,\n');
        fprintf('they may need to be dropped from your final cohort and Table 1 updated):\n');
        disp(resultsT(strcmp(resultsT.status, 'FAILED'), :));
    end

    if testOneSubjectOnly && nOK > 0
        fprintf(['\n=== Sanity checks before running the full batch ===\n' ...
            '1. Check %s for a ROISignals_*.mat file for this subject.\n' ...
            '2. Load it: s = load(''path_to_file.mat''); size(s.ROISignals) should be nTimepoints x 200.\n' ...
            '3. Check the RealignParameter folder for rp_*.txt -- this has 6 columns\n' ...
            '   (3 translation, 3 rotation) per timepoint, needed for your motion exclusion step.\n' ...
            '4. If all of that looks right, rerun with testOneSubjectOnly=false.\n'], workingDir);
    end
end


function clean = sanitizeLogMessage(rawMsg)
    % Strips embedded newlines/carriage returns and caps length, so an
    % error message can NEVER corrupt the CSV log structure regardless of
    % what MATLAB/DPARSF/SPM puts in ME.message. This is the root-cause
    % fix for repeated log corruption seen throughout today's session --
    % some error messages (e.g. parallel job failures) contain literal
    % embedded newlines, which produce fragile multi-line quoted CSV
    % fields that break if the write is ever interrupted even slightly
    % early (Ctrl+C, crash, disk hiccup).
    clean = strrep(rawMsg, sprintf('\r\n'), ' | ');
    clean = strrep(clean, newline, ' | ');
    clean = strrep(clean, char(13), ' | ');
    clean = regexprep(clean, '\s*\|\s*(\|\s*)+', ' | ');   % collapse repeated separators
    clean = strtrim(clean);
    maxLen = 300;
    if length(clean) > maxLen
        clean = [clean(1:maxLen) '...(truncated)'];
    end
end

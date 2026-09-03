function result = processOneSubjectDPARSF(sid, workingDir, atlasPath, splitType)
% PROCESSONESUBJECTDPARSF  Runs the full preprocessing + ROI extraction +
% cleanup pipeline for ONE subject. Extracted from runDPARSFPreprocessing
% so identical, already-proven logic is shared between serial (for) and
% parallel (parfor) execution, rather than duplicated and risking drift.
%
% Returns a struct: subject, status ('ok'/'ok_no_roi'/'FAILED'), message
% Never throws -- all errors are caught and returned in the result struct,
% so this is safe to call from inside a parfor loop.

    % SPM cmdline mode must be (re-)set per worker process when running
    % in parallel, since each parfor worker is a separate MATLAB process
    % with its own state. Cheap and idempotent, safe to call every time.
    try
        spm('defaults', 'fmri');
        spm_get_defaults('cmdline', true);
    catch
        % if SPM isn't initialized yet for some reason, let the main try
        % block below surface a clearer error
    end

    try
        Cfg = buildDPARSFCfg(workingDir, atlasPath, splitType);
        Cfg.SubjectID = {sid};

        % Read this subject's real TR directly from their functional
        % NIfTI header, bypassing DPARSF's TRInfo.tsv caching mechanism.
        funcFiles = dir(fullfile(workingDir, 'FunRaw', sid, '*.nii*'));
        if isempty(funcFiles)
            error('no functional file found to read TR from');
        end
        srcFuncFile = fullfile(funcFiles(1).folder, funcFiles(1).name);
        tempUnzipped = '';
        if endsWith(srcFuncFile, '.gz')
            tempDir = tempname;
            mkdir(tempDir);
            gunzip(srcFuncFile, tempDir);
            [~, gzName] = fileparts(funcFiles(1).name);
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
        % attempt first (see runDPARSFPreprocessing.m for full rationale).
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

        % Select only ONE functional run per subject (see
        % runDPARSFPreprocessing.m for full rationale -- some sites have
        % multiple runs per subject, which breaks DPARSF's
        % FunctionalSessionNumber=1 assumption if all are copied in).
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
        else
            chosenFuncFile = srcFuncFilesAll(1);
        end
        destFuncFile = fullfile(destFun, chosenFuncFile.name);
        copyfile(fullfile(chosenFuncFile.folder, chosenFuncFile.name), destFun);

        % Verify copied files are actually visible before handing off to
        % DPARSF (see runDPARSFPreprocessing.m for full rationale).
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

        % Pre-gunzip ourselves rather than relying on DPARSF's own
        % internal gunzip, which fails silently for NYU/OHSU (see
        % runDPARSFPreprocessing.m for full rationale).
        if endsWith(destFuncFile, '.gz')
            gunzip(destFuncFile, destFun);
            delete(destFuncFile);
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

        otherStageFolders = {'FunImgA', 'FunImgAR', 'FunImgARC', 'FunImgARCW', ...
            'FunImgARCWF', 'FunImgARCovs', 'Masks', 'T1ImgCoreg', ...
            'T1ImgNewSegment', 'RealignParameter'};
        for osf = 1:numel(otherStageFolders)
            p = fullfile(workingDir, otherStageFolders{osf}, sid);
            if exist(p, 'dir')
                try
                    rmdir(p, 's');
                catch
                end
            end
        end

        [Error] = DPARSFA_run(Cfg); %#ok<NASGU>

        % Immediately extract ROI signals for this subject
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
            catch
                % roiOK stays false; reported via status below
            end
        end

        % Copy the small motion-parameter file too
        rpFiles = dir(fullfile(workingDir, 'RealignParameter', sid, 'rp_*.txt'));
        if ~isempty(rpFiles)
            if ~exist(essentialDir, 'dir'), mkdir(essentialDir); end
            copyfile(fullfile(rpFiles(1).folder, rpFiles(1).name), essentialDir);
        end

        if roiOK
            status = 'ok';
            message = '';
        else
            status = 'ok_no_roi';
            message = 'preprocessing succeeded but ROI extraction did not';
        end

        % Clean up large intermediate folders for THIS subject only
        foldersToClean = {'FunImg', 'T1Img', 'FunImgA', 'FunImgAR', 'FunImgARC', ...
            'FunImgARCW', 'FunImgARCWF', 'FunImgARCovs', 'Masks', ...
            'T1ImgCoreg', 'T1ImgNewSegment', 'RealignParameter'};
        for fc = 1:numel(foldersToClean)
            p = fullfile(workingDir, foldersToClean{fc}, sid);
            if exist(p, 'dir')
                try
                    rmdir(p, 's');
                catch
                    % file lock -- leaves scratch data in place, not fatal
                end
            end
        end

        result = struct('subject', sid, 'status', status, 'message', message);

    catch ME
        result = struct('subject', sid, 'status', 'FAILED', 'message', sanitizeLogMessageLocal(ME.message));
    end
end


function clean = sanitizeLogMessageLocal(rawMsg)
    % See sanitizeLogMessage in runDPARSFPreprocessing.m for full
    % explanation -- strips embedded newlines that otherwise corrupt the
    % CSV log if a write is ever interrupted mid-message.
    clean = strrep(rawMsg, sprintf('\r\n'), ' | ');
    clean = strrep(clean, newline, ' | ');
    clean = strrep(clean, char(13), ' | ');
    clean = regexprep(clean, '\s*\|\s*(\|\s*)+', ' | ');
    clean = strtrim(clean);
    maxLen = 300;
    if length(clean) > maxLen
        clean = [clean(1:maxLen) '...(truncated)'];
    end
end

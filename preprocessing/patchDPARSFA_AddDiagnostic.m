function patchDPARSFA_AddDiagnostic(dparsfaRunPath)
% PATCHDPARSFA_ADDDIAGNOSTIC  Inserts a diagnostic print directly before
% the line that crashes with "Index exceeds array bounds" (Nii =
% nifti(DirImg(1).name) in the "Removing First Time Points" section).
% This shows DPARSF's OWN view of pwd() and dir('*.nii') at the exact
% moment of failure -- necessary because our own external diagnostic
% (checking the file via full path) has proven the file exists moments
% earlier, yet DPARSF's internal relative-path check still fails. Only
% DPARSF's own perspective, printed from inside its own code, can
% resolve this discrepancy.
%
% Makes a timestamped backup before touching anything.

    if ~exist(dparsfaRunPath, 'file')
        error('File not found: %s', dparsfaRunPath);
    end

    [d, n, e] = fileparts(dparsfaRunPath);
    backupPath = fullfile(d, sprintf('%s_backup_%s%s', n, datestr(now, 'yyyymmdd_HHMMSS'), e));
    copyfile(dparsfaRunPath, backupPath);
    fprintf('Backed up original to: %s\n', backupPath);

    txt = fileread(dparsfaRunPath);

    % Match specifically within the "Removing First Time Points" section,
    % using the unique surrounding error-message text as an anchor --
    % the bare "Nii = nifti(DirImg(1).name)" pattern alone appears 9
    % times throughout the file (once per processing stage), and a
    % previous attempt at this patch blindly took the first textual
    % occurrence, which was NOT the actual crash site (explains why that
    % attempt's diagnostic never printed and the crash line number never
    % shifted). This version anchors on "Removing First" specifically,
    % which is unique to this one section.
    pattern = ['(Error in Removing First.*?Nii\s*=\s*nifti\(DirImg\(1\)\.name\);)'];

    matches = regexp(txt, pattern, 'tokens');
    if isempty(matches)
        fprintf('No matches found with the anchored pattern -- falling back to generic pattern (less precise).\n');
        pattern = 'Nii\s*=\s*nifti\(DirImg\(1\)\.name\);';
        matches = regexp(txt, pattern, 'match');
    end
    nMatches = numel(matches);

    if nMatches == 0
        fprintf('No matches found -- paste me the exact line text if this happens.\n');
        return
    end

    % Find the full matched span (from "Error in Removing First" through
    % to "Nii = nifti(DirImg(1).name);") to locate the unique occurrence,
    % then insert the diagnostic just before the crash line WITHIN that
    % span (not replacing the whole thing, which includes text we want
    % to keep unchanged).
    [startIdx, endIdx] = regexp(txt, pattern, 'start', 'end', 'once');
    fullMatchText = txt(startIdx:endIdx);

    % Within this uniquely-identified span, find where the actual crash
    % line starts, so we insert the diagnostic immediately before it.
    crashLinePattern = 'Nii\s*=\s*nifti\(DirImg\(1\)\.name\);';
    crashLineStartInMatch = regexp(fullMatchText, crashLinePattern, 'start', 'once');
    insertPos = startIdx + crashLineStartInMatch - 1;

    diagnosticCode = [ ...
        'fprintf(''[DPARSF-DEBUG] pwd=%s\n'', pwd); ' ...
        'dirCheckDebug = dir(''*.nii''); ' ...
        'fprintf(''[DPARSF-DEBUG] dir(*.nii) found %d files:\n'', numel(dirCheckDebug)); ' ...
        'for zzDebug=1:numel(dirCheckDebug), fprintf(''[DPARSF-DEBUG]   %s (%d bytes)\n'', dirCheckDebug(zzDebug).name, dirCheckDebug(zzDebug).bytes); end; ' ...
        'dirCheckDebugGz = dir(''*.nii.gz''); ' ...
        'fprintf(''[DPARSF-DEBUG] dir(*.nii.gz) found %d files:\n'', numel(dirCheckDebugGz)); ' ...
        'for zzDebug=1:numel(dirCheckDebugGz), fprintf(''[DPARSF-DEBUG]   %s\n'', dirCheckDebugGz(zzDebug).name); end; ' ...
        'dirCheckDebugAll = dir(''*''); ' ...
        'fprintf(''[DPARSF-DEBUG] ALL files in this dir: ''); ' ...
        'for zzDebug=1:numel(dirCheckDebugAll), if ~dirCheckDebugAll(zzDebug).isdir, fprintf(''%s | '', dirCheckDebugAll(zzDebug).name); end; end; fprintf(''\n''); ' ...
        ];

    txtPatched = [txt(1:insertPos-1), diagnosticCode, txt(insertPos:end)];

    fid = fopen(dparsfaRunPath, 'w');
    fwrite(fid, txtPatched, 'char');
    fclose(fid);

    fprintf('Patched the "Removing First Time Points" occurrence specifically (anchored match) in %s\n', dparsfaRunPath);
    fprintf('Diagnostic inserted immediately before the crash line.\n');
end

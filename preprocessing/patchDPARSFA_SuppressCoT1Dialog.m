function patchDPARSFA_SuppressCoT1Dialog(dparsfaRunPath)
% PATCHDPARSFA_SUPPRESSCOT1DIALOG  Patches DPARSFA_run.m to stop showing
% the "No co* T1 image is found... use without co?" popup dialog, which
% blocks unattended batch processing (some DPABI versions have an
% IsAllowGUI guard around this already; yours apparently doesn't).
%
% Since we ALREADY deliberately chose IsNeedReorientCropT1Img=0 (skipping
% the step that creates "co*"-prefixed files), the answer to this dialog
% is ALWAYS "Yes" (use the T1 image without co) -- so we replace the
% dialog call with a hardcoded "Yes" answer instead of showing it.
%
% dparsfaRunPath: path to your DPARSFA_run.m, e.g.
%   'C:\Users\ASUS\Downloads\DPABI\DPARSF\DPARSFA_run.m'
%
% Makes a timestamped backup before touching anything.

    if ~exist(dparsfaRunPath, 'file')
        error('File not found: %s', dparsfaRunPath);
    end

    % ---- Backup first ----
    [d, n, e] = fileparts(dparsfaRunPath);
    backupPath = fullfile(d, sprintf('%s_backup_%s%s', n, datestr(now, 'yyyymmdd_HHMMSS'), e));
    copyfile(dparsfaRunPath, backupPath);
    fprintf('Backed up original to: %s\n', backupPath);

    % ---- Read, patch, write ----
    txt = fileread(dparsfaRunPath);

    % Pattern 1: the questdlg Yes/No "use T1 without co?" prompt -- always
    % safe to auto-answer "Yes" since we deliberately skip T1 cropping.
    pattern1 = '(?s)button\s*=\s*questdlg\(\[.*?No co\* T1 image is found.*?''Yes'',''No'',''Yes''\);';
    replacement1 = 'button = ''Yes''; %#PATCHED: auto-answer to skip GUI dialog for unattended batch runs';

    % Pattern 2: the errordlg "too many T1 images" case -- this is a
    % GENUINE per-subject data ambiguity (multiple T1 files, unclear
    % which to use), NOT safe to silently pick one. Converting to a real
    % MATLAB error() (rather than a non-blocking errordlg popup) ensures
    % this subject is cleanly caught by our try/catch and logged as
    % FAILED with a clear reason, instead of either blocking on a GUI
    % dialog or silently continuing with ambiguous/wrong data.
    pattern2 = '(?s)errordlg\(\[.*?No co\* T1 image.*?too many T1 images.*?\],''No co\* T1 image is found''\);';
    replacement2 = ['error(''Too many T1 images detected in T1Img directory for this ' ...
        'subject -- ambiguous which to use.''); %#PATCHED: was errordlg, now a catchable error'];

    [matches1] = regexp(txt, pattern1, 'match');
    [matches2] = regexp(txt, pattern2, 'match');
    nMatches1 = numel(matches1);
    nMatches2 = numel(matches2);

    txtPatched = regexprep(txt, pattern1, replacement1);
    txtPatched = regexprep(txtPatched, pattern2, replacement2);
    nMatches = nMatches1 + nMatches2;

    if nMatches == 0
        fprintf(['No matches found for either pattern -- either this file has a\n' ...
            'different phrasing (yet another DPABI version?), or it was already patched.\n' ...
            'No changes made. Send me the exact text around "No co* T1 image is\n' ...
            'found" from your file if you want me to adjust the patterns.\n']);
        return
    end

    fid = fopen(dparsfaRunPath, 'w');
    fwrite(fid, txtPatched, 'char');
    fclose(fid);

    fprintf('Patched %d total occurrence(s) in %s\n', nMatches, dparsfaRunPath);
    fprintf('  - %d questdlg "use without co?" prompt(s) -> auto-answered Yes\n', nMatches1);
    fprintf('  - %d errordlg "too many T1 images" case(s) -> converted to catchable error()\n', nMatches2);
    fprintf(['If this doesn''t total the number of dialogs you found via manual search,\n' ...
        'there may be a third variant -- paste me any remaining unmatched text.\n']);
end

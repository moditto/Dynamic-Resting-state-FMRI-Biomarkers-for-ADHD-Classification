function patchDPARSFA_FixParallelWorkersNumberCheck(dparsfaRunPath)
% PATCHDPARSFA_FIXPARALLELWORKERSNUMBERCHECK  Fixes the exact crash:
%   "Unrecognized field name 'ParallelWorkersNumber'."
%   Error in DPARSFA_run (line ~1688)
%   if isempty(gcp('nocreate')) && AutoDataProcessParameter.ParallelWorkersNumber~=0
%
% ROOT CAUSE: DPARSF's internal AutoDataProcessParameter structure is
% built from the Cfg struct we pass in, but apparently only copies a
% whitelisted subset of fields -- setting Cfg.ParallelWorkersNumber
% ourselves does not reliably propagate into AutoDataProcessParameter,
% so this line crashes when the field was never actually set.
%
% FIX: add an isfield() check before accessing the field, so the
% condition safely evaluates to false (skip parallel pool creation) if
% the field is missing, instead of crashing.
%
% dparsfaRunPath: path to your DPARSFA_run.m
% Makes a timestamped backup before touching anything.

    if ~exist(dparsfaRunPath, 'file')
        error('File not found: %s', dparsfaRunPath);
    end

    [d, n, e] = fileparts(dparsfaRunPath);
    backupPath = fullfile(d, sprintf('%s_backup_%s%s', n, datestr(now, 'yyyymmdd_HHMMSS'), e));
    copyfile(dparsfaRunPath, backupPath);
    fprintf('Backed up original to: %s\n', backupPath);

    txt = fileread(dparsfaRunPath);

    pattern = ['isempty\(gcp\(''nocreate''\)\)\s*&&\s*' ...
        'AutoDataProcessParameter\.ParallelWorkersNumber\s*~=\s*0'];
    replacement = ['isempty(gcp(''nocreate'')) && isfield(AutoDataProcessParameter,' ...
        '''ParallelWorkersNumber'') && AutoDataProcessParameter.ParallelWorkersNumber~=0'];

    matches = regexp(txt, pattern, 'match');
    nMatches = numel(matches);

    if nMatches == 0
        fprintf(['No matches found for the exact pattern -- the line may be formatted\n' ...
            'slightly differently in your version. Paste me the exact line (with a few\n' ...
            'lines of surrounding context) from around the reported error line number,\n' ...
            'and I''ll adjust the pattern.\n']);
        return
    end

    txtPatched = regexprep(txt, pattern, replacement);

    fid = fopen(dparsfaRunPath, 'w');
    fwrite(fid, txtPatched, 'char');
    fclose(fid);

    fprintf('Patched %d occurrence(s) in %s\n', nMatches, dparsfaRunPath);
end

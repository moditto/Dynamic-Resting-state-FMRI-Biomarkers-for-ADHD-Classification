function patchDPARSFA_DisableInternalParfor(dparsfaRunPath)
% PATCHDPARSFA_DISABLEINTERNALPARFOR  Converts every literal 'parfor'
% keyword in DPARSFA_run.m to 'for'. This is the definitive fix for
% intermittent failures like:
%   "The temporary variable 'X' will be cleared at the beginning of each
%    iteration of the parfor-loop..."
%   "Index exceeds the number of array elements."
%   "Unrecognized field name ParallelWorkersNumber."
%
% ROOT CAUSE: DPARSF's source code uses the literal `parfor` keyword for
% its per-subject processing loop. On a machine WITHOUT Parallel
% Computing Toolbox, MATLAB silently treats parfor identically to a
% normal for-loop. On a machine WITH the toolbox installed (like this
% one), MATLAB enforces parfor's strict variable-scoping rules even when
% configured for a single worker -- and this code relies on variables
% persisting across iterations in a way that violates those rules,
% causing intermittent failures depending on iteration scheduling.
%
% Setting Cfg.ParallelWorkersNumber=1 or disabling MATLAB's pool
% auto-create does NOT fix this, because the literal `parfor` keyword is
% still being compiled with its strict rules regardless of worker count.
% The only reliable fix is changing the keyword itself.
%
% Since our entire pipeline design already processes exactly one subject
% per DPARSFA_run call, there is no downside to this -- we never wanted
% DPARSF's internal parallelism active in the first place.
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

    % Match the literal keyword 'parfor' as a whole word (word boundary
    % on both sides), so we don't accidentally match something like a
    % variable named 'myparforflag' -- \<parfor\> style boundary via \b
    pattern = '\<parfor\>';
    matches = regexp(txt, pattern, 'match');
    nMatches = numel(matches);

    if nMatches == 0
        fprintf('No literal "parfor" keyword found -- file may already be patched, or uses a different pattern.\n');
        return
    end

    txtPatched = regexprep(txt, pattern, 'for');

    fid = fopen(dparsfaRunPath, 'w');
    fwrite(fid, txtPatched, 'char');
    fclose(fid);

    fprintf('Patched %d occurrence(s) of "parfor" -> "for" in %s\n', nMatches, dparsfaRunPath);
    fprintf('This should eliminate all parfor-related variable-scoping failures.\n');
end
